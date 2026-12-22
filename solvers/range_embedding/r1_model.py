"""Physical representations of a logical BQM on a fixed minor embedding.

    model = PhysicalModel(logical_bqm, hardware, embedding)
    reference = model.ocean()
    base = model.allocate(fields="random", couplers="level", seed=7)
    other = model.shuffle(base, seed=8)
    cycle = model.program(other, config, seed=9)
    logical_dac = reconstruct(other, cycle, "corrected")

Each candidate is an emulator EmbeddedProblem, ready for physical sampling.
The original logical problem is always expressed in SPIN coordinates.
Run checks from the project root with python -m solvers.range_embedding.r1_model.
"""
from __future__ import annotations

import math

import dimod
import numpy as np

from solvers.simulated_quantum_annealing.s1_hardware import (
    Hardware, ProgrammedProblem, Programmer, ProgrammingConfig,
)
from solvers.simulated_quantum_annealing.s2_embedding import (
    EmbeddedProblem, build_embedding, chain_strengths, source_graph, validate_embedding,
)


def _pieces(value, count, rule, cap, rng):
    """Sign-preserving allocations in a stable physical site order."""
    if rule == "random":
        return value * rng.dirichlet(np.ones(count))
    if rule == "uniform":
        used = count
    elif rule == "concentrated":
        used = 1
    elif rule == "level":
        # Smallest number of equal pieces that respects the common cap.
        used = max(1, math.ceil(abs(value) / cap - 1e-12)) if value else 1
    else:
        raise ValueError(f"Unknown allocation rule {rule!r}")
    pieces = np.zeros(count)
    pieces[:used] = value / used
    return pieces


class PhysicalModel:
    """Cache the available sites for many allocations on one topology.

    Chain edges include every hardware edge internal to each chain.
    Coupler keys follow logical variable order, including nonnumeric labels.
    Physical sites are sorted by hardware label for reproducible placement.
    """

    def __init__(self, logical_bqm: dimod.BinaryQuadraticModel, hardware: Hardware,
                 embedding):
        self.hardware = hardware
        self.logical = logical_bqm.change_vartype(dimod.SPIN, inplace=False)
        graph = source_graph(self.logical)
        chains = validate_embedding(embedding, graph, hardware.graph)
        self.embedding = {v: tuple(sorted(chain)) for v, chain in chains.items()}
        self.owner = {q: v for v, chain in self.embedding.items() for q in chain}
        order = {v: i for i, v in enumerate(self.logical.variables)}
        internal = {v: [] for v in self.embedding}
        external = {edge: [] for edge in graph.edges}
        for q in sorted(self.owner):
            for r in sorted(hardware.graph[q]):
                if r <= q or r not in self.owner:
                    continue
                u, v = self.owner[q], self.owner[r]
                if u == v:
                    internal[u].append((q, r))
                else:
                    edge = (u, v) if order[u] < order[v] else (v, u)
                    if edge in external:
                        external[edge].append((q, r))
        self.chain_edges = {v: tuple(edges) for v, edges in internal.items()}
        self.couplers = {e: tuple(edges) for e, edges in external.items()}

        # Symmetric usable ranges define the level baseline. Programmer
        # applies the actual asymmetric limits and signed group constraints.
        self.rho = min(map(abs, hardware.h_range)) / min(map(abs, hardware.j_range))
        h_peak = max((abs(self.logical.get_linear(v)) / len(chain)
                      for v, chain in self.embedding.items()), default=0.)
        j_peak = max((abs(self.logical.get_quadratic(*edge)) / len(sites)
                      for edge, sites in self.couplers.items()), default=0.)
        self.level = max(h_peak / self.rho, j_peak)

    def ocean(self, *, chain_strength=None) -> EmbeddedProblem:
        """Build the emulator's reference allocation on this exact embedding."""
        return build_embedding(self.logical, self.hardware, self.embedding, chain_strength=chain_strength)

    def _build(self, h, J, strengths, builder):
        # Do not create inactive edges. The emulator adds ICE to every
        # represented coupler, even if its nominal value is exactly zero.
        active = {edge: value for edge, value in J.items() if value != 0}
        offset = self.logical.offset - math.fsum(
            active.get(edge, 0.) for edges in self.chain_edges.values() for edge in edges
        )
        physical = dimod.BinaryQuadraticModel.from_ising(h, active, offset)
        return EmbeddedProblem.from_physical(
            self.logical, physical, self.embedding, self.hardware,
            strengths=strengths, builder=builder,
        )

    def allocate(self, *, fields="uniform", couplers="uniform", chain_strength=None,
                 relative_chain_multiplier=None, seed=None) -> EmbeddedProblem:
        """Build an independent, validated candidate.

        Each rule can be uniform, concentrated, level or random (Dirichlet).
        Concentrated and level use the first available sites. Use shuffle()
        to vary those positions. Chain strength accepts a scalar, a mapping
        per logical spin, or None for the emulator's uniform torque rule.
        """
        rules = {"uniform", "concentrated", "level", "random"}
        if fields not in rules or couplers not in rules:
            raise ValueError(f"Choose allocation rules from {sorted(rules)}")
        strengths = chain_strengths(
            self.logical, self.embedding, strength=chain_strength,
            relative_chain_multiplier=relative_chain_multiplier,
        )
        # Separate streams keep one channel fixed when the other rule changes.
        h_rng, j_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
        h, J = {}, {}
        for v, chain in self.embedding.items():
            values = _pieces(self.logical.get_linear(v), len(chain), fields,
                             self.level * self.rho, h_rng)
            h.update(zip(chain, values))
            J.update(dict.fromkeys(self.chain_edges[v], -strengths.values[v]))
        for edge, sites in self.couplers.items():
            values = _pieces(self.logical.get_quadratic(*edge), len(sites),
                             couplers, self.level, j_rng)
            J.update(zip(sites, values))
        return self._build(h, J, strengths, f"range({fields},{couplers})")

    def _check(self, problem):
        if ({v: tuple(sorted(c)) for v, c in problem.embedding.items()} != self.embedding
                or not self.logical.is_equal(problem.logical)):
            raise ValueError("Candidate belongs to a different problem or embedding")

    def shuffle(self, problem: EmbeddedProblem, *, seed=None, fields=True,
                couplers=True) -> EmbeddedProblem:
        """Permute each term's pieces, including unused slots, keeping bonds fixed.

        Uniform allocations and single-site terms are invariant. A shuffle
        can return the same placement, so trials need not be distinct.
        """
        self._check(problem)
        physical = problem.physical
        h_rng, j_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
        h, J = dict(physical.linear), {}
        for edges in self.chain_edges.values():
            for edge in edges:
                J[edge] = physical.get_quadratic(*edge, default=0.)
        if fields:
            for chain in self.embedding.values():
                h.update(zip(chain, h_rng.permutation([h[q] for q in chain])))
        for sites in self.couplers.values():
            values = [physical.get_quadratic(*e, default=0.) for e in sites]
            J.update(zip(sites, j_rng.permutation(values) if couplers else values))
        return self._build(h, J, problem.strengths, f"shuffle({problem.builder})")

    def program(self, problem: EmbeddedProblem, config: ProgrammingConfig | None = None,
                *, seed=None, gauge=None) -> ProgrammedProblem:
        """Program once. Keep this cycle for paired comparisons across stages."""
        self._check(problem)
        return Programmer(self.hardware, config).program(
            problem.ideal, rng=np.random.default_rng(seed), gauge=gauge,
        )


def programmed_arrays(problem: EmbeddedProblem, cycle: ProgrammedProblem, stage="corrected"):
    """Read one stage in the original spin frame, retaining physical energy units."""
    if cycle.ideal is not problem.ideal:
        raise ValueError("Use the candidate that produced this programming cycle")
    if stage not in ("ideal", "target", "scaled", "quantised", "corrected", "noisy"):
        raise ValueError(f"Unknown programming stage {stage!r}")
    ar = getattr(cycle, stage)
    return ar if stage == "ideal" or cycle.gauge is None else ar.gauge(cycle.gauge)


def reconstruct(problem: EmbeddedProblem, cycle: ProgrammedProblem,
                stage="corrected", *, original_units=False) -> dimod.BinaryQuadraticModel:
    """Recover intact-chain logical coefficients in the original spin frame.

    Default units retain the programmed energy scale for sampling. For error
    analysis original_units divides out the applied scale. In both cases the
    arbitrary constant is anchored to the corresponding logical offset, so
    chain energy shifts cannot enter a landscape comparison.
    """
    effective = problem.effective_logical(programmed_arrays(problem, cycle, stage))
    scale = 1. if stage in ("ideal", "target") else cycle.factor
    effective.offset = problem.logical.offset * scale
    if original_units:
        effective.scale(1. / scale)
    return effective


if __name__ == "__main__":
    # One fixed embedding with two sites for both the x field and the x-y bond.
    hw = Hardware.ideal_zephyr(m=2)
    graph = hw.graph
    a, b, c = next((a, b, c) for a, b in graph.edges
                   for c in graph[a] if c in graph[b])
    logical = dimod.BinaryQuadraticModel.from_ising(
        {"x": 0.4, "y": -0.1}, {("x", "y"): -1.5}, offset=2.5,
    )
    model = PhysicalModel(logical, hw, {"x": [a, b], "y": [c]})
    reference = model.ocean(chain_strength=3.)
    np.testing.assert_allclose([reference.physical.get_quadratic(q, c) for q in (a, b)], [-.75, -.75])
    assert reference.physical.get_quadratic(a, b) == -3.
    sites = model.couplers["x", "y"]
    assert len(sites) == 2
    assert len(model.chain_edges["x"]) == 1
    assert not model.chain_edges["y"]
    assert np.isclose(model.level, 0.75)
    print("Chains", model.embedding)
    print("Available couplers", sites)
    print("Level", model.level)

    # Check each allocation before and after moving its pieces.
    for rule in ("uniform", "concentrated", "level", "random"):
        base = model.allocate(fields=rule, couplers=rule, chain_strength=3., seed=5)
        shuffled = model.shuffle(base, seed=6)
        assert shuffled.physical.is_equal(model.shuffle(base, seed=6).physical)
        for candidate in (base, shuffled):
            physical = candidate.physical
            h = [physical.get_linear(q) for q in model.embedding["x"]]
            J = [physical.get_quadratic(*edge, default=0.) for edge in sites]
            np.testing.assert_allclose([sum(h), physical.get_linear(c), sum(J)],
                                       [0.4, -0.1, -1.5])
            assert physical.get_quadratic(a, b) == -3.
            assert np.isclose(physical.offset - 3., logical.offset)
            if candidate is base:
                original_h, original_J = h, J
            else:
                np.testing.assert_allclose(sorted(h), sorted(original_h))
                np.testing.assert_allclose(sorted(J), sorted(original_J))
        if rule == "uniform":
            np.testing.assert_allclose(original_h, [0.2, 0.2])
            np.testing.assert_allclose(original_J, [-0.75, -0.75])
        elif rule == "concentrated":
            np.testing.assert_allclose(original_h, [0.4, 0.])
            np.testing.assert_allclose(original_J, [-1.5, 0.])
        elif rule == "level":
            np.testing.assert_allclose(original_h, [0.4, 0.])
            np.testing.assert_allclose(original_J, [-0.75, -0.75])
        else:
            repeat = model.allocate(fields=rule, couplers=rule, chain_strength=3., seed=5)
            assert base.physical.is_equal(repeat.physical)
        print(f"{rule:12} h {original_h} -> {h}    J {original_J} -> {J}")

    # Check the model's programming and reconstruction interface without
    # sampling. With DAC and ICE disabled, undoing scale and gauge must
    # recover the input coefficients and offset.
    mixed = model.allocate(fields="random", couplers="level", chain_strength=3., seed=7)
    cycle = model.program(mixed, gauge=[1, -1, 1])
    np.testing.assert_allclose(programmed_arrays(mixed, cycle).J, mixed.ideal.J * cycle.factor)
    with np.testing.assert_raises(ValueError):
        programmed_arrays(reference, cycle)
    for original_units in (False, True):
        recovered = reconstruct(mixed, cycle, original_units=original_units)
        scale = 1. if original_units else cycle.factor
        np.testing.assert_allclose(
            [recovered.get_linear("x"), recovered.get_linear("y"),
             recovered.get_quadratic("x", "y"), recovered.offset],
            scale * np.array([0.4, -0.1, -1.5, 2.5]),
        )
    print("Recovered logical model in original units", recovered)
    print("All r1_model checks passed.")
