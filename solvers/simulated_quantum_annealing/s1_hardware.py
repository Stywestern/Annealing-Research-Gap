"""
Zephyr hardware and physical Hamiltonian programming.

This module defines:

    IsingArrays         Numerical representation of an Ising Hamiltonian.
    Schedule            Annealing energy scales A(s) and B(s).
    Hardware            Zephyr topology and physical programming constraints.
    SystematicICE       Persistent control errors associated with the device.
    ProgrammingConfig   Experimental resolution and noise parameters.
    ProgrammedProblem   Intermediate and final physical Hamiltonians.
    Programmer          Complete hardware programming procedure.

The offline reference device uses the documented Advantage2_system1
temperature and topology, together with published Zephyr programming limits.

For an actual working graph and solver-specific limits, use Hardware.from_qpu()
and save the resulting hardware definition for subsequent offline experiments.
"""

from __future__ import annotations

import hashlib
import json
import os

from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import dimod
import networkx as nx
import numpy as np

from dwave.system.coupling_groups import coupling_groups


# ============================================================================
# Constants
# ============================================================================

KB_OVER_H_GHZ_PER_K = 20.83661912

DEFAULT_SCHEDULE_CSV = os.environ.get(
    "QPU_SCHEDULE_CSV",
    str(Path(__file__).with_name("standard_annealing_schedule_Ad2Sys1.csv"))
)

TOL = 1e-10


# ============================================================================
# 1. Ising representation
# ============================================================================

@dataclass
class IsingArrays:
    """
    Ising Hamiltonian in sparse numerical form.

        E(s) = h @ s + sum(J[k] * s[rows[k]] * s[cols[k]])

    The ordering of labels determines the column ordering of physical samples.
    Each coupling is stored once.

    Constant energy offsets are omitted because they do not affect sampling.
    """

    labels: list
    h: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    J: np.ndarray

    def __post_init__(self):
        self.labels = list(self.labels)
        self.h = np.asarray(self.h, dtype=float)
        self.J = np.asarray(self.J, dtype=float)

        rows = np.asarray(self.rows)
        cols = np.asarray(self.cols)

        for indices in (rows, cols):
            if indices.size and not np.issubdtype(indices.dtype, np.integer):
                raise TypeError("Coupling indices must be integers")

        self.rows = rows.astype(int, copy=False)
        self.cols = cols.astype(int, copy=False)

        n = len(self.labels)

        if self.h.shape != (n,):
            raise ValueError("One linear coefficient is required per variable")

        if self.J.ndim != 1 or self.rows.shape != self.J.shape or self.cols.shape != self.J.shape:
            raise ValueError("rows, cols and J must be one-dimensional arrays of equal length")

        if len(set(self.labels)) != n:
            raise ValueError("Variable labels must be unique")

        if not np.all(np.isfinite(self.h)) or not np.all(np.isfinite(self.J)):
            raise ValueError("Ising coefficients must be finite")

        if self.J.size:
            if min(self.rows.min(), self.cols.min()) < 0:
                raise ValueError("Negative coupling index")

            if max(self.rows.max(), self.cols.max()) >= n:
                raise ValueError("Coupling index exceeds the number of variables")

            if np.any(self.rows == self.cols):
                raise ValueError("Self-couplings are not allowed")

            keys = np.minimum(self.rows, self.cols) * n + np.maximum(self.rows, self.cols)

            if np.unique(keys).size != self.J.size:
                raise ValueError("A coupling must appear only once")

    @classmethod
    def from_bqm(cls, bqm):
        if bqm.vartype is not dimod.SPIN:
            raise ValueError("Expected a SPIN BQM")

        labels = list(bqm.variables)
        index = {v: i for i, v in enumerate(labels)}

        h = np.array([bqm.get_linear(v) for v in labels])
        quad = [(index[u], index[v], bias) for u, v, bias in bqm.iter_quadratic()]

        if quad:
            rows, cols, J = zip(*quad)
        else:
            rows, cols, J = [], [], []

        return cls(labels, h, rows, cols, J)

    def to_bqm(self):
        h = {v: float(bias) for v, bias in zip(self.labels, self.h)}

        J = {
            (self.labels[i], self.labels[j]): float(bias)
            for i, j, bias in zip(self.rows, self.cols, self.J)
        }

        return dimod.BinaryQuadraticModel.from_ising(h, J)

    def with_values(self, h=None, J=None):
        """Keep the structure and replace numerical coefficients."""

        return replace(
            self,
            h=self.h if h is None else h,
            J=self.J if J is None else J,
        )

    def energies(self, samples):
        samples = np.asarray(samples, dtype=float)

        if samples.ndim != 2 or samples.shape[1] != len(self.labels):
            raise ValueError("Expected samples with shape (num_reads, num_variables)")

        linear = samples @ self.h
        quadratic = np.sum(self.J * samples[:, self.rows] * samples[:, self.cols], axis=1)

        return linear + quadratic

    def gauge(self, g):
        """Apply a spin-reversal transformation."""

        g = np.asarray(g)

        if g.shape != self.h.shape or not np.all(np.isin(g, (-1, 1))):
            raise ValueError("A gauge must contain one +1 or -1 per qubit")

        h = self.h * g
        J = self.J * g[self.rows] * g[self.cols]

        return self.with_values(h=h, J=J)

    @property
    def n_qubits(self):
        return len(self.labels)

    @property
    def n_couplers(self):
        return len(self.J)


def energies(ar, samples):
    return ar.energies(samples)


def random_gauge(n, rng):
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=n)


def undo_gauge(samples, g):
    return np.asarray(samples) * np.asarray(g)


# ============================================================================
# 2. Annealing schedule
# ============================================================================

def beta_eff(B_ghz, temperature_mk):
    """Effective inverse temperature in scaled Ising energy units."""

    if not np.isfinite(temperature_mk) or temperature_mk <= 0:
        raise ValueError("Temperature must be positive and finite")

    if not np.isfinite(B_ghz) or B_ghz < 0:
        raise ValueError("B must be finite and non-negative")

    kT = KB_OVER_H_GHZ_PER_K * temperature_mk * 1e-3

    return 0.5 * B_ghz / kT


@dataclass
class Schedule:
    """Annealing schedule with energy scales expressed in GHz."""

    s: np.ndarray
    A: np.ndarray
    B: np.ndarray
    source: str = "unknown"

    def __post_init__(self):
        self.s = np.asarray(self.s, dtype=float)
        self.A = np.asarray(self.A, dtype=float)
        self.B = np.asarray(self.B, dtype=float)

        self.validate()

    @classmethod
    def from_csv(cls, path=None):
        path = Path(path or DEFAULT_SCHEDULE_CSV)

        data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2), ndmin=2)

        return cls(data[:, 0], data[:, 1], data[:, 2], source=path.name)

    def validate(self):
        if self.s.ndim != 1 or len(self.s) < 2:
            raise ValueError("Schedule must contain at least two points")

        if self.s.shape != self.A.shape or self.s.shape != self.B.shape:
            raise ValueError("Schedule columns must have equal length")

        if not all(np.all(np.isfinite(x)) for x in (self.s, self.A, self.B)):
            raise ValueError("Schedule contains non-finite values")

        if not np.all(np.diff(self.s) > 0):
            raise ValueError("Annealing fraction must be strictly increasing")

        if abs(self.s[0]) > TOL or abs(self.s[-1] - 1.0) > TOL:
            raise ValueError("Annealing fraction must start at 0 and finish at 1")

        if self.A[0] <= self.A[-1] or self.B[0] >= self.B[-1]:
            raise ValueError("Expected A to decrease and B to increase across the schedule")

    def at(self, s):
        A = np.interp(s, self.s, self.A)
        B = np.interp(s, self.s, self.B)

        return float(A), float(B)

    def at_many(self, s):
        s = np.asarray(s, dtype=float)

        return np.interp(s, self.s, self.A), np.interp(s, self.s, self.B)

    def crossing(self):
        """Approximate annealing fraction at which A(s) and B(s) intersect."""

        d = self.A - self.B
        crossings = np.flatnonzero(d[:-1] * d[1:] <= 0)

        if not crossings.size:
            return None

        i = crossings[0]

        if d[i] == d[i + 1]:
            return float(self.s[i])

        fraction = d[i] / (d[i] - d[i + 1])

        return float(self.s[i] + fraction * (self.s[i + 1] - self.s[i]))

    def provenance(self):
        data = np.concatenate([self.s, self.A, self.B]).tobytes()

        return {
            "source": self.source,
            "points": len(self.s),
            "sha256": hashlib.sha256(data).hexdigest(),
            "crossing_s": self.crossing(),
            "A_range_ghz": [float(self.A.min()), float(self.A.max())],
            "B_range_ghz": [float(self.B.min()), float(self.B.max())],
        }


# ============================================================================
# 3. Zephyr hardware
# ============================================================================

def _check_range(name, limits):
    lo, hi = limits

    if not np.isfinite(lo) or not np.isfinite(hi) or not lo < 0 < hi:
        raise ValueError(f"Invalid {name}: {limits}")

    return float(lo), float(hi)


def _edge(u, v):
    """Canonical ordering of an undirected physical coupler."""

    return (u, v) if u < v else (v, u)


@dataclass
class Hardware:
    """
    Zephyr hardware definition.

    Offline defaults use the Advantage2_system1 topology and temperature.
    The group range is taken from D-Wave's published Zephyr example.

    A real solver's reported programming limits take precedence when
    constructing the hardware through from_qpu().
    """

    graph: nx.Graph

    name: str = "ideal_zephyr_Z12"
    topology: dict = field(default_factory=lambda: {"type": "zephyr", "shape": [12, 4]})

    h_range: tuple = (-4.0, 4.0)
    j_range: tuple = (-2.0, 1.0)
    per_group_coupling_range: tuple = (-13.0, 10.0)

    temperature_mk: float = 20.0

    properties: dict = field(default_factory=dict)
    source: str = "documented_reference"

    def __post_init__(self):
        if self.topology.get("type") != "zephyr":
            raise ValueError("This emulator supports Zephyr hardware only")

        if self.graph.graph.get("family") != "zephyr":
            raise ValueError("Expected a Zephyr graph with its topology metadata")

        if self.graph.is_directed() or self.graph.is_multigraph():
            raise ValueError("Expected an undirected simple graph")

        if nx.number_of_selfloops(self.graph):
            raise ValueError("Hardware graph contains self-loops")

        if not all(isinstance(q, (int, np.integer)) and q >= 0 for q in self.graph):
            raise ValueError("Expected non-negative integer hardware labels")

        self.h_range = _check_range("h_range", self.h_range)
        self.j_range = _check_range("j_range", self.j_range)

        self.per_group_coupling_range = _check_range(
            "per_group_coupling_range", self.per_group_coupling_range
        )

        if not np.isfinite(self.temperature_mk) or self.temperature_mk <= 0:
            raise ValueError("Invalid hardware temperature")

        # The coupling-group cache depends on the graph remaining unchanged.
        self.graph = nx.freeze(self.graph.copy())

    @classmethod
    def ideal_zephyr(cls, m=12, t=4):
        """Construct a defect-free Zephyr graph for offline experiments."""

        import dwave_networkx as dnx

        graph = dnx.zephyr_graph(m, t)

        return cls(
            graph=graph,
            name=f"ideal_zephyr_Z({m},{t})",
            topology={"type": "zephyr", "shape": [m, t]},
        )

    @classmethod
    def from_qpu(cls, solver="Advantage2_system1", temperature_mk=None):
        """Fetch solver properties and working graph without submitting a problem."""

        from dwave.system import DWaveSampler

        with DWaveSampler(solver=solver) as sampler:
            p = sampler.properties
            name = sampler.solver.name
            graph = sampler.to_networkx_graph()

            if p["topology"]["type"] != "zephyr":
                raise ValueError(f"{name} is not a Zephyr device")

            if temperature_mk is None:
                if name == "Advantage2_system1" or name.startswith("Advantage2_system1."):
                    temperature_mk = 20.0
                else:
                    raise ValueError(
                        f"Supply the documented qubit temperature for {name}"
                    )

            properties = {k: v for k, v in p.items() if k not in ("qubits", "couplers")}

            return cls(
                graph=graph,
                name=name,
                topology=dict(p["topology"]),
                h_range=tuple(p["h_range"]),
                j_range=tuple(p["extended_j_range"]),
                per_group_coupling_range=tuple(p["per_group_coupling_range"]),
                temperature_mk=temperature_mk,
                properties=properties,
                source="solver_properties",
            )

    @cached_property
    def groups(self):
        """Physical coupling groups provided by Ocean for this Zephyr graph."""

        return tuple(
            tuple(_edge(u, v) for u, v in group)
            for group in coupling_groups(self.graph)
            if group
        )

    @cached_property
    def edge_groups(self):
        """Map each physical coupler to its groups at both endpoints."""

        mapping = {}

        for group_id, group in enumerate(self.groups):
            for edge in group:
                mapping.setdefault(edge, []).append(group_id)

        for u, v in self.graph.edges:
            edge = _edge(u, v)

            if len(mapping.get(edge, [])) != 2:
                raise ValueError(f"Unexpected Zephyr group membership for {edge}")

        return {edge: tuple(ids) for edge, ids in mapping.items()}

    def beta(self, B_ghz):
        return beta_eff(B_ghz, self.temperature_mk)

    def save(self, path):
        data = {
            "name": self.name,
            "topology": self.topology,
            "h_range": self.h_range,
            "j_range": self.j_range,
            "per_group_coupling_range": self.per_group_coupling_range,
            "temperature_mk": self.temperature_mk,
            "properties": self.properties,
            "source": self.source,

            "nodes": sorted(map(int, self.graph.nodes)),
            "edges": sorted(_edge(int(u), int(v)) for u, v in self.graph.edges),
        }

        Path(path).write_text(json.dumps(data, default=str), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Restore the working graph together with its Zephyr metadata."""

        import dwave_networkx as dnx

        data = json.loads(Path(path).read_text(encoding="utf-8"))

        m, t = data["topology"]["shape"]
        nodes = data.pop("nodes")
        edges = [tuple(edge) for edge in data.pop("edges")]

        graph = dnx.zephyr_graph(m, t, node_list=nodes, edge_list=edges)

        return cls(graph=graph, **data)

    def summary(self):
        return (
            f"{self.name}: {self.graph.number_of_nodes()} qubits, "
            f"{self.graph.number_of_edges()} couplers, "
            f"{len(self.groups)} coupling groups"
        )

    def provenance(self):
        nodes = sorted(map(int, self.graph.nodes))
        edges = sorted(_edge(int(u), int(v)) for u, v in self.graph.edges)

        graph_data = json.dumps([nodes, edges], separators=(",", ":")).encode()

        return {
            "name": self.name,
            "source": self.source,
            "topology": self.topology,
            "n_qubits": len(nodes),
            "n_couplers": len(edges),
            "n_groups": len(self.groups),
            "graph_sha256": hashlib.sha256(graph_data).hexdigest(),
            "h_range": self.h_range,
            "j_range": self.j_range,
            "per_group_coupling_range": self.per_group_coupling_range,
            "temperature_mk": self.temperature_mk,
        }


# ============================================================================
# 4. Programming configuration and control errors
# ============================================================================

@dataclass(frozen=True)
class SystematicICE:
    """
    Persistent offsets attached to physical qubits and couplers.

    The same seed produces the same device offsets regardless of the order in which problems are programmed.
    """

    sigma_h: float = 0.0
    sigma_j: float = 0.0
    seed: int = 0

    def __post_init__(self):
        for sigma in (self.sigma_h, self.sigma_j):
            if not np.isfinite(sigma) or sigma < 0:
                raise ValueError("Systematic ICE deviations must be finite and non-negative")

        if not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("Systematic ICE seed must be a non-negative integer")

    @cached_property
    def _qubit_offsets(self):
        return {}

    @cached_property
    def _coupler_offsets(self):
        return {}

    def offsets(self, ar):
        dh = np.zeros_like(ar.h)
        dJ = np.zeros_like(ar.J)

        if self.sigma_h:
            for i, q in enumerate(ar.labels):
                q = int(q)

                if q not in self._qubit_offsets:
                    rng = np.random.default_rng([self.seed, 0, q])
                    self._qubit_offsets[q] = rng.normal(0, self.sigma_h)

                dh[i] = self._qubit_offsets[q]

        if self.sigma_j:
            for k, (i, j) in enumerate(zip(ar.rows, ar.cols)):
                edge = _edge(int(ar.labels[i]), int(ar.labels[j]))

                if edge not in self._coupler_offsets:
                    rng = np.random.default_rng([self.seed, 1, *edge])
                    self._coupler_offsets[edge] = rng.normal(0, self.sigma_j)

                dJ[k] = self._coupler_offsets[edge]

        return dh, dJ


@dataclass(frozen=True)
class ProgrammingConfig:
    """
    Experimental assumptions about finite resolution and control errors.

    DAC steps are expressed in programmed h and J units.
    None disables quantization for the corresponding coefficient type.

    ICE deviations are also expressed in programmed coefficient units.
    """

    dac_step_h: float | None = None
    dac_step_j: float | None = None

    ice_sigma_h: float = 0.0
    ice_sigma_j: float = 0.0

    systematic: SystematicICE | None = None

    def __post_init__(self):
        for step in (self.dac_step_h, self.dac_step_j):
            if step is not None and (not np.isfinite(step) or step <= 0):
                raise ValueError("DAC steps must be finite and positive")

        for sigma in (self.ice_sigma_h, self.ice_sigma_j):
            if not np.isfinite(sigma) or sigma < 0:
                raise ValueError("ICE deviations must be finite and non-negative")

        if self.systematic is not None and not isinstance(self.systematic, SystematicICE):
            raise TypeError("systematic must be a SystematicICE object")

    def provenance(self):
        systematic = None

        if self.systematic is not None:
            systematic = {
                "sigma_h": self.systematic.sigma_h,
                "sigma_j": self.systematic.sigma_j,
                "seed": self.systematic.seed,
            }

        return {
            "dac_step_h": self.dac_step_h,
            "dac_step_j": self.dac_step_j,
            "ice_sigma_h": self.ice_sigma_h,
            "ice_sigma_j": self.ice_sigma_j,
            "systematic": systematic,
        }


# ============================================================================
# 5. Numerical utilities
# ============================================================================

def _limit(values, limits):
    """Largest non-negative multiplier keeping all values inside the range."""

    lo, hi = limits

    if not values.size:
        return np.inf

    factor = np.inf

    largest = values.max()
    smallest = values.min()

    if largest > 0:
        factor = min(factor, hi / largest)

    if smallest < 0:
        factor = min(factor, lo / smallest)

    return float(factor)


def quantise_uniform(values, limits, step):
    """
    Round to the nearest representable value on a zero-centered grid.

    Restrict integer codes before converting them back to physical units.
    This avoids introducing off-grid coefficients at the hardware boundaries.
    """

    values = np.asarray(values, dtype=float)

    if step is None:
        return values.copy()

    if not np.isfinite(step) or step <= 0:
        raise ValueError("DAC step must be finite and positive")

    lo, hi = limits

    code_min = np.ceil(lo / step - TOL)
    code_max = np.floor(hi / step + TOL)

    codes = np.rint(values / step)
    codes = np.clip(codes, code_min, code_max)

    return codes * step


def dynamic_range(values):
    """Ratio of largest to smallest nonzero absolute coefficient."""

    values = np.abs(np.asarray(values))
    values = values[values > 0]

    if not values.size:
        return None

    return float(values.max() / values.min())


def _error_stats(reference, actual):
    error = actual - reference

    if not error.size:
        return {"mae": 0.0, "rmse": 0.0, "max": 0.0}

    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "max": float(np.max(np.abs(error))),
    }


def _zeroed_stats(reference, actual):
    active = reference != 0
    total = int(active.sum())
    lost = int(np.count_nonzero(active & (actual == 0)))

    return {
        "nonzero_before": total,
        "zeroed": lost,
        "zeroed_pct": 100.0 * lost / total if total else 0.0,
    }


# ============================================================================
# 6. Programming result
# ============================================================================

@dataclass
class ProgrammedProblem:
    """
    Intermediate Hamiltonians produced during one programming cycle.

    ideal       Original physical Ising model.
    target      Model after the optional gauge transformation.
    scaled      Model after hardware normalization.
    quantised   Model after DAC rounding.
    corrected   Model after enforcing aggregate limits again.
    noisy       Realized model supplied to the sampler.
    """

    ideal: IsingArrays
    target: IsingArrays
    scaled: IsingArrays
    quantised: IsingArrays
    corrected: IsingArrays
    noisy: IsingArrays

    gauge: np.ndarray | None

    factor: float
    binding: str
    limits: dict

    group_sums_scaled: np.ndarray
    group_sums_quantised: np.ndarray
    group_sums_corrected: np.ndarray

    correction: dict
    config: ProgrammingConfig

    def diagnostics(self):
        """Summarize the actual numerical transformations of this cycle."""

        s = self.scaled
        q = self.quantised
        c = self.corrected
        p = self.noisy

        return {
            "scale_factor": self.factor,
            "binding_constraint": self.binding,

            "scale_limits": {
                name: float(value) if np.isfinite(value) else None
                for name, value in self.limits.items()
            },

            "dac_step_h": self.config.dac_step_h,
            "dac_step_j": self.config.dac_step_j,

            "dynamic_range_h": dynamic_range(c.h),
            "dynamic_range_j": dynamic_range(c.J),
            "dynamic_range_all": dynamic_range(np.r_[c.h, c.J]),

            "h_resolution": _zeroed_stats(s.h, c.h),
            "J_resolution": _zeroed_stats(s.J, c.J),

            "dac_error_h": _error_stats(s.h, q.h),
            "dac_error_j": _error_stats(s.J, q.J),

            "correction_error_j": _error_stats(q.J, c.J),

            "ice_error_h": _error_stats(c.h, p.h),
            "ice_error_j": _error_stats(c.J, p.J),

            "total_error_h": _error_stats(s.h, p.h),
            "total_error_j": _error_stats(s.J, p.J),

            "correction": self.correction,
        }

    def in_original_frame(self):
        """Express the realized Hamiltonian in the original spin coordinates."""

        if self.gauge is None:
            return self.noisy

        return self.noisy.gauge(self.gauge)


# ============================================================================
# 7. Physical hardware programming
# ============================================================================

class Programmer:
    """
    Map a physical Ising model onto Zephyr hardware.

    One call to program() represents one programming cycle.
    """

    def __init__(self, hardware: Hardware, config: ProgrammingConfig | None = None):
        self.hw = hardware
        self.config = config if config is not None else ProgrammingConfig()

    # ------------------------------------------------------------------------
    # Problem validation and coupling groups
    # ------------------------------------------------------------------------

    def group_indices(self, ar):
        """
        Identify the two coupling groups associated with each active edge.

        The returned array has shape (number of couplers, 2).
        """

        missing = [q for q in ar.labels if q not in self.hw.graph]

        if missing:
            raise ValueError(f"Unknown physical qubits: {missing[:5]}")

        indices = np.empty((ar.n_couplers, 2), dtype=int)
        lookup = self.hw.edge_groups

        for k, (i, j) in enumerate(zip(ar.rows, ar.cols)):
            edge = _edge(ar.labels[i], ar.labels[j])

            if edge not in lookup:
                raise ValueError(f"Coupler {edge} does not exist on {self.hw.name}")

            indices[k] = lookup[edge]

        return indices

    def group_sums(self, J, indices):
        """Signed sum of all active couplings belonging to each hardware group."""

        return np.bincount(
            indices.ravel(),
            weights=np.repeat(J, 2),
            minlength=len(self.hw.groups),
        )

    # ------------------------------------------------------------------------
    # Automatic scaling
    # ------------------------------------------------------------------------

    def scaling_factor(self, ar, indices=None):
        """Calculate the maximum common scaling permitted by the device."""

        if indices is None:
            indices = self.group_indices(ar)

        sums = self.group_sums(ar.J, indices)

        limits = {
            "h": _limit(ar.h, self.hw.h_range),
            "J": _limit(ar.J, self.hw.j_range),
            "per_group": _limit(sums, self.hw.per_group_coupling_range),
        }

        binding = min(limits, key=limits.get)
        factor = limits[binding]

        if not np.isfinite(factor):
            factor = 1.0
            binding = "none"

        return factor, binding, limits

    def scale(self, ar, indices=None):
        factor, binding, limits = self.scaling_factor(ar, indices)

        scaled = ar.with_values(h=ar.h * factor, J=ar.J * factor)

        return scaled, factor, binding, limits

    # ------------------------------------------------------------------------
    # DAC quantization
    # ------------------------------------------------------------------------

    def quantise(self, ar):
        h = quantise_uniform(ar.h, self.hw.h_range, self.config.dac_step_h)
        J = quantise_uniform(ar.J, self.hw.j_range, self.config.dac_step_j)

        return ar.with_values(h=h, J=J)

    # ------------------------------------------------------------------------
    # Conservative correction of aggregate coupling violations
    # ------------------------------------------------------------------------

    def correct_groups(self, ar, indices, sums=None):
        """
        Reduce offending couplings in whole DAC steps until all groups fit.

        This is an emulator approximation for aggregate violations introduced
        by rounding. Each correction moves a coefficient toward zero.

        A coupler belongs to two groups, so both sums must be updated.
        """

        lo, hi = self.hw.per_group_coupling_range
        step = self.config.dac_step_j

        if sums is None:
            sums = self.group_sums(ar.J, indices)

        sums = sums.copy()
        violations = (sums < lo - TOL) | (sums > hi + TOL)

        info = {
            "groups_violated": int(violations.sum()),
            "couplers_changed": 0,
            "dac_steps_removed": 0,
            "total_change": 0.0,
            "max_change": 0.0,
        }

        if not violations.any():
            return ar, sums, info

        if step is None:
            raise RuntimeError("Continuous scaling produced an invalid group sum")

        # Work with integer DAC codes to avoid accumulating rounding errors.
        codes = np.rint(ar.J / step).astype(np.int64)

        members = {}

        for k, (a, b) in enumerate(indices):
            members.setdefault(a, []).append(k)
            members.setdefault(b, []).append(k)

        # Each iteration removes one DAC step. Coefficients can only move toward zero, so the procedure has a finite termination bound.
        remaining = sum(abs(int(code)) for code in codes)

        while True:
            excess = np.maximum(sums - hi, lo - sums)

            group = int(np.argmax(excess))

            if excess[group] <= TOL:
                break

            if remaining <= 0:
                raise RuntimeError("Unable to restore coupling-group feasibility")

            direction = 1 if sums[group] > hi else -1

            candidates = [
                k for k in members[group]
                if codes[k] * direction > 0
            ]

            if not candidates:
                raise RuntimeError(f"No valid correction for coupling group {group}")

            # Reduce the largest offending coefficient first.
            # Physical labels provide deterministic tie-breaking.
            def priority(k):
                i, j = ar.rows[k], ar.cols[k]
                edge = _edge(ar.labels[i], ar.labels[j])

                return -abs(int(codes[k])), edge

            k = min(candidates, key=priority)

            codes[k] -= direction
            sums[indices[k]] -= direction * step

            remaining -= 1
            info["dac_steps_removed"] += 1

        J = codes * step
        change = np.abs(J - ar.J)

        info["couplers_changed"] = int(np.count_nonzero(change > TOL))
        info["total_change"] = float(change.sum())
        info["max_change"] = float(change.max()) if change.size else 0.0

        corrected = ar.with_values(J=J)

        # Recalculate independently to avoid accumulated floating-point drift.
        sums = self.group_sums(corrected.J, indices)

        if np.any(sums < lo - TOL) or np.any(sums > hi + TOL):
            raise RuntimeError("Coupling-group correction failed")

        return corrected, sums, info

    # ------------------------------------------------------------------------
    # Integrated control errors
    # ------------------------------------------------------------------------

    def add_noise(self, ar, rng=None):
        """Apply persistent device offsets and independent programming errors."""

        cfg = self.config

        h = ar.h.copy()
        J = ar.J.copy()

        if cfg.systematic is not None:
            dh, dJ = cfg.systematic.offsets(ar)

            h += dh
            J += dJ

        if cfg.ice_sigma_h or cfg.ice_sigma_j:
            if rng is None:
                raise ValueError("An RNG is required when random ICE is enabled")

            if cfg.ice_sigma_h:
                h += rng.normal(0.0, cfg.ice_sigma_h, size=h.shape)

            if cfg.ice_sigma_j:
                J += rng.normal(0.0, cfg.ice_sigma_j, size=J.shape)

        return ar.with_values(h=h, J=J)

    # ------------------------------------------------------------------------
    # Complete programming cycle
    # ------------------------------------------------------------------------

    def program(self, ideal: IsingArrays, rng=None, gauge=None):
        """Program one physical Ising Hamiltonian onto the device."""

        indices = self.group_indices(ideal)

        # 1. Transform into the requested spin coordinates.
        if gauge is None:
            target = ideal
        else:
            gauge = np.asarray(gauge).copy()
            target = ideal.gauge(gauge)

        # 2. Apply the maximum common hardware scaling.
        scaled, factor, binding, limits = self.scale(target, indices)
        scaled_sums = self.group_sums(scaled.J, indices)

        # 3. Apply the DAC resolution.
        quantised = self.quantise(scaled)
        quantised_sums = self.group_sums(quantised.J, indices)

        # 4. Restore aggregate feasibility if rounding introduced violations.
        corrected, corrected_sums, correction = self.correct_groups(
            quantised, indices, quantised_sums
        )

        # 5. Realize the programmed Hamiltonian with control errors.
        noisy = self.add_noise(corrected, rng)

        return ProgrammedProblem(
            ideal=ideal,
            target=target,
            scaled=scaled,
            quantised=quantised,
            corrected=corrected,
            noisy=noisy,
            gauge=gauge,
            factor=factor,
            binding=binding,
            limits=limits,
            group_sums_scaled=scaled_sums,
            group_sums_quantised=quantised_sums,
            group_sums_corrected=corrected_sums,
            correction=correction,
            config=self.config,
        )

    def provenance(self):
        return {
            "hardware": self.hw.provenance(),
            "programming": self.config.provenance(),
            "scaling": "common_factor_zephyr",
            "quantization": "uniform_zero_centered",
            "group_correction": "largest_magnitude_toward_zero",
        }


# ============================================================================
# 8. Small standalone checks
# ============================================================================

if __name__ == "__main__":

    # ------------------------------------------------------------------------
    # Hardware and schedule
    # ------------------------------------------------------------------------

    hw = Hardware.ideal_zephyr(m=2)

    print(hw.summary())
    print("Field range:", hw.h_range)
    print("Coupler range:", hw.j_range)
    print("Group limits:", hw.per_group_coupling_range)

    schedule = Schedule(
        s=[0.0, 0.5, 1.0],
        A=[10.0, 4.0, 0.0],
        B=[0.0, 4.0, 12.0],
    )

    assert schedule.at(0.5) == (4.0, 4.0)
    assert np.isclose(schedule.crossing(), 0.5)

    print("\nSchedule interpolation passed")


    # ------------------------------------------------------------------------
    # A small physical Ising problem
    # ------------------------------------------------------------------------

    u, v = next(iter(hw.graph.edges))

    bqm = dimod.BinaryQuadraticModel.from_ising(
        {u: 8.0, v: 0.36},
        {(u, v): -3.0},
    )

    ideal = IsingArrays.from_bqm(bqm)
    programmer = Programmer(hw)

    program = programmer.program(ideal)

    print("\nOriginal h:", ideal.h)
    print("Original J:", ideal.J)
    print("Scale factor:", program.factor)
    print("Binding constraint:", program.binding)
    print("Scaled h:", program.scaled.h)
    print("Scaled J:", program.scaled.J)

    assert np.isclose(program.factor, 0.5)
    assert program.binding == "h"
    assert np.allclose(program.scaled.h, ideal.h * 0.5)
    assert np.allclose(program.scaled.J, ideal.J * 0.5)


    # ------------------------------------------------------------------------
    # An ordinary coupling can use the entire negative extended range
    # ------------------------------------------------------------------------

    negative = ideal.with_values(h=np.zeros(2), J=np.array([-4.0]))
    program = programmer.program(negative)

    assert np.isclose(program.factor, 0.5)
    assert np.isclose(program.scaled.J[0], -2.0)

    positive = negative.with_values(J=np.array([4.0]))
    program = programmer.program(positive)

    assert np.isclose(program.factor, 0.25)
    assert np.isclose(program.scaled.J[0], 1.0)

    print("\nAsymmetric coupling limits passed")


    # ------------------------------------------------------------------------
    # DAC resolution
    # ------------------------------------------------------------------------

    cfg = ProgrammingConfig(dac_step_h=0.25, dac_step_j=0.10)
    programmer = Programmer(hw, cfg)

    program = programmer.program(ideal)

    print("\nQuantised h:", program.quantised.h)
    print("Quantised J:", program.quantised.J)

    assert np.allclose(program.quantised.h / 0.25, np.rint(program.quantised.h / 0.25))
    assert np.allclose(program.quantised.J / 0.10, np.rint(program.quantised.J / 0.10))

    assert np.allclose(program.noisy.h, program.corrected.h)
    assert np.allclose(program.noisy.J, program.corrected.J)


    # ------------------------------------------------------------------------
    # Coupling-group scaling and correction
    # ------------------------------------------------------------------------

    group = next(g for g in hw.groups if len(g) >= 7)

    J = {edge: -2.0 for edge in group[:7]}
    bqm = dimod.BinaryQuadraticModel.from_ising({}, J)

    ar = IsingArrays.from_bqm(bqm)

    cfg = ProgrammingConfig(dac_step_j=0.5)
    programmer = Programmer(hw, cfg)

    program = programmer.program(ar)

    print("\nGroup scale factor:", program.factor)
    print("Binding constraint:", program.binding)
    print("Quantised J:", program.quantised.J)
    print("Corrected J:", program.corrected.J)
    print("Correction:", program.correction)

    assert program.binding == "per_group"
    assert np.isclose(program.factor, 13.0 / 14.0)

    assert np.isclose(program.group_sums_quantised.min(), -14.0)
    assert np.isclose(program.group_sums_corrected.min(), -13.0)

    assert program.correction["dac_steps_removed"] == 2
    assert np.all(np.abs(program.corrected.J) <= np.abs(program.quantised.J) + TOL)


    # ------------------------------------------------------------------------
    # Gauge transformation and energy preservation
    # ------------------------------------------------------------------------

    gauge = np.array([1, -1])
    samples = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])

    transformed = ideal.gauge(gauge)

    assert np.allclose(
        ideal.energies(samples),
        transformed.energies(samples * gauge),
    )

    program = programmer.program(ideal, gauge=gauge)

    assert program.scaled.J[0] <= hw.j_range[1] + TOL

    print("\nGauge transformation passed")


    # ------------------------------------------------------------------------
    # Random and systematic control errors
    # ------------------------------------------------------------------------

    cfg = ProgrammingConfig(
        ice_sigma_h=0.01,
        ice_sigma_j=0.01,
        systematic=SystematicICE(0.005, 0.005, seed=7),
    )

    programmer = Programmer(hw, cfg)

    first = programmer.program(ideal, rng=np.random.default_rng(42))
    second = programmer.program(ideal, rng=np.random.default_rng(42))

    assert np.array_equal(first.noisy.h, second.noisy.h)
    assert np.array_equal(first.noisy.J, second.noisy.J)

    print("\nRealized h:", first.noisy.h)
    print("Realized J:", first.noisy.J)

    print("\nProgramming diagnostics:")
    print(json.dumps(first.diagnostics(), indent=2))

    print("\nAll hardware checks passed.")