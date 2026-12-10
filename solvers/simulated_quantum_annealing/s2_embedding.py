"""
Minor embedding and physical Ising model construction.

This module is responsible for:

    - Finding embeddings on a Zephyr hardware graph.
    - Validating externally supplied embeddings.
    - Calculating embedding statistics and resource usage.
    - Determining chain strengths.
    - Constructing the ideal physical Hamiltonian.
    - Verifying logical equivalence when chains are intact.

Hardware scaling, quantization and control errors belong to s1_hardware.

External algorithms can supply either an embedding, a custom embedding builder, or a completely constructed physical SPIN BQM.
"""

from __future__ import annotations

import time

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import dimod
import networkx as nx
import numpy as np

from dwave.embedding import embed_bqm
from dwave.embedding.chain_strength import uniform_torque_compensation

if __package__:
    from .s1_hardware import Hardware, IsingArrays
else:
    from s1_hardware import Hardware, IsingArrays


# ============================================================================
# 1. Embedding utilities
# ============================================================================

class EmbeddingError(ValueError):
    """Invalid embedding or inconsistent physical Hamiltonian."""


def source_graph(bqm):
    """Logical interaction graph, including isolated variables."""

    graph = nx.Graph()
    graph.add_nodes_from(bqm.variables)

    graph.add_edges_from(
        (u, v) for u, v, bias in bqm.iter_quadratic() if bias != 0
    )

    return graph


def validate_embedding(embedding, src, tgt):
    """
    Validate a minor embedding and return a normalized copy.

    Each logical variable must have a nonempty connected chain.
    Chains must be disjoint and every logical interaction must have
    at least one available physical coupler.
    """

    if not isinstance(embedding, Mapping):
        raise TypeError("Embedding must map logical variables to physical chains")

    missing = set(src) - set(embedding)
    extra = set(embedding) - set(src)

    if missing:
        raise EmbeddingError(f"Missing logical variables: {list(missing)[:5]}")

    if extra:
        raise EmbeddingError(f"Unknown logical variables: {list(extra)[:5]}")

    chains = {}
    owner = {}

    # Check individual chains.
    for v in src:
        chain = tuple(embedding[v])

        if not chain:
            raise EmbeddingError(f"Variable {v!r} has an empty chain")

        for q in chain:
            if q not in tgt:
                raise EmbeddingError(f"Qubit {q!r} is not available on the hardware")

            if q in owner:
                raise EmbeddingError(
                    f"Qubit {q!r} occurs more than once, "
                    f"in chains {owner[q]!r} and {v!r}"
                )

            owner[q] = v

        if len(chain) > 1 and not nx.is_connected(tgt.subgraph(chain)):
            raise EmbeddingError(f"Chain for {v!r} is disconnected")

        chains[v] = chain

    # Check that every logical interaction can be represented.
    for u, v in src.edges:
        a, b = chains[u], chains[v]

        if len(a) > len(b):
            a, b = b, a

        other = set(b)

        if not any(q in other for p in a for q in tgt[p]):
            raise EmbeddingError(
                f"No physical coupler connects logical variables {u!r} and {v!r}"
            )

    return chains


def embedding_stats(embedding):
    lengths = [len(chain) for chain in embedding.values()]

    return {
        "logical": len(lengths),
        "physical": sum(lengths),
        "max_chain": max(lengths, default=0),
        "min_chain": min(lengths, default=0),
        "mean_chain": sum(lengths) / len(lengths) if lengths else 0.0,
        "hist": dict(sorted(Counter(lengths).items())),
    }


def embedding_footprint(embedding, target=None, label=None, seconds=None):
    """Structural resource usage of an embedding."""

    stats = embedding_stats(embedding)

    stats["hist"] = {str(k): v for k, v in stats["hist"].items()}

    if label is not None:
        stats["label"] = label

    if seconds is not None:
        stats["seconds"] = round(float(seconds), 3)

    if target is not None:
        available = sum(
            target.subgraph(chain).number_of_edges()
            for chain in embedding.values()
        )

        stats["available_chain_couplers"] = available
        stats["device_qubits_used_pct"] = (
            100.0 * stats["physical"] / max(1, target.number_of_nodes())
        )

    return stats


# ============================================================================
# 2. Embedding search
# ============================================================================

def embed_minorminer(src, tgt, seed=0, tries=20, timeout=120.0, initial=None):
    """Find an embedding, optionally starting from an existing one."""

    import minorminer

    kwargs = {
        "random_seed": seed,
        "tries": tries,
        "timeout": timeout,
    }

    if initial is not None:
        kwargs["initial_chains"] = {v: list(chain) for v, chain in initial.items()}

    embedding = minorminer.find_embedding(src, tgt, **kwargs)

    return embedding or None


def embed_layout(src, tgt, seed=0, timeout=120.0):
    """Layout-aware minorminer embedding."""

    from minorminer import layout

    embedding = layout.find_embedding(src, tgt, random_seed=seed, timeout=timeout)

    return embedding or None


def embed_clique(src, tgt):
    """Structured clique embedding using the Zephyr hardware topology."""

    from minorminer import busclique

    embedding = busclique.find_clique_embedding(list(src.nodes), tgt)

    return embedding or None


def max_embeddable_clique(tgt):
    """Largest clique returned by busclique for the given working graph."""

    from minorminer.busclique import busgraph_cache

    return len(busgraph_cache(tgt).largest_clique())


class EmbeddingSet(dict):
    """Successful embeddings together with a record of all search attempts."""

    def __init__(self):
        super().__init__()

        self.attempts = []
        self.source = {}
        self.target = ""

    def report(self, chosen=None):
        return {
            "source_graph": self.source,
            "target": self.target,
            "chosen": chosen,
            "attempts": self.attempts,
        }


def _complete_isolated(embedding, src, tgt):
    """
    Assign unused qubits to isolated logical variables omitted by a search.

    This is only applied to internally generated embeddings. External
    embeddings are expected to describe every logical variable explicitly.
    """

    chains = {v: tuple(chain) for v, chain in embedding.items()}
    used = {q for chain in chains.values() for q in chain}

    available = iter(q for q in tgt if q not in used)

    for v in src:
        if v not in chains and src.degree(v) == 0:
            q = next(available, None)

            if q is None:
                raise EmbeddingError("No remaining qubits for isolated variables")

            chains[v] = (q,)

    return chains


def _search(method, src, tgt, seed, timeout, found):
    """Run a single embedding search."""

    if method == "clique":
        return embed_clique(src, tgt)

    if method == "minorminer":
        return embed_minorminer(src, tgt, seed=seed, timeout=timeout)

    if method == "layout":
        return embed_layout(src, tgt, seed=seed, timeout=timeout)

    if method == "mm_from_clique":
        if "clique" not in found:
            raise EmbeddingError("A successful clique embedding is required")

        initial = found["clique"]["embedding"]

        return embed_minorminer(src, tgt, seed=seed, timeout=timeout, initial=initial)

    raise ValueError(f"Unknown embedding method: {method}")


def find_embeddings(bqm, hardware, methods=("clique", "minorminer"),
                    seeds=(0, 1, 2), timeout=120.0, verbose=True):
    """
    Try the requested embedding methods and retain all valid results.

    Available methods:
        clique
        minorminer
        layout
        mm_from_clique

    The clique method is called once. The remaining methods run once per seed.
    """

    valid_methods = {"clique", "minorminer", "layout", "mm_from_clique"}

    methods = tuple(methods)
    seeds = tuple(seeds)

    unknown = set(methods) - valid_methods

    if unknown:
        raise ValueError(f"Unknown embedding methods: {unknown}")

    src = source_graph(bqm)
    tgt = hardware.graph

    found = EmbeddingSet()

    found.source = {
        "n_vars": src.number_of_nodes(),
        "n_edges": src.number_of_edges(),
        "density": nx.density(src),
    }

    found.target = hardware.summary()

    # Necessary feasibility conditions.
    if src.number_of_nodes() > tgt.number_of_nodes():
        raise EmbeddingError("More logical variables than physical qubits")

    if src.number_of_edges() > tgt.number_of_edges():
        raise EmbeddingError("More logical interactions than physical couplers")

    if verbose:
        print(f"Logical problem: {len(src)} variables, {src.number_of_edges()} interactions")
        print(found.target)

    # Embedding searches need only consider interacting variables.
    active = src.subgraph([v for v in src if src.degree(v) > 0]).copy()

    for method in methods:
        method_seeds = (None,) if method == "clique" else seeds

        for seed in method_seeds:
            label = method if seed is None else f"{method}_seed{seed}"
            start = time.perf_counter()

            record = {
                "label": label,
                "method": method,
                "seed": seed,
                "ok": False,
            }

            try:
                if active:
                    embedding = _search(method, active, tgt, seed, timeout, found)

                    if not embedding:
                        raise EmbeddingError("No embedding found")

                else:
                    embedding = {}

                embedding = _complete_isolated(embedding, src, tgt)
                embedding = validate_embedding(embedding, src, tgt)

                seconds = time.perf_counter() - start
                stats = embedding_stats(embedding)

                found[label] = {
                    "embedding": embedding,
                    "stats": stats,
                    "seconds": seconds,
                    "footprint": embedding_footprint(embedding, tgt, label, seconds),
                }

                record.update(ok=True, stats=stats, seconds=seconds)

                if verbose:
                    print(
                        f"{label:<24} {stats['physical']} qubits, "
                        f"max chain {stats['max_chain']}, "
                        f"mean chain {stats['mean_chain']:.2f}, "
                        f"{seconds:.2f}s"
                    )

            except Exception as exc:
                record["seconds"] = time.perf_counter() - start
                record["error"] = f"{type(exc).__name__}: {exc}"

                if verbose:
                    print(f"{label:<24} Failed: {record['error']}")

            found.attempts.append(record)

    return found


def select_best(embeddings, key=("physical", "max_chain")):
    """Select an embedding using an ordered tuple of structural criteria."""

    if not embeddings:
        raise EmbeddingError("No valid embedding available")

    def score(label):
        stats = embeddings[label]["stats"]

        return tuple(stats[name] for name in key)

    label = min(embeddings, key=score)

    return label, embeddings[label]["embedding"]


# ============================================================================
# 3. Chain strengths
# ============================================================================

@dataclass
class ChainStrengths:
    """
    Requested chain strengths in original logical energy units.

    Values are positive magnitudes. The corresponding physical chain interactions are ferromagnetic.
    """

    values: dict
    method: str
    uniform: float | None = None
    capped: bool = False

    def summary(self):
        values = list(self.values.values())

        return {
            "method": self.method,
            "uniform": self.uniform,
            "capped": self.capped,
            "minimum": min(values, default=0.0),
            "maximum": max(values, default=0.0),
            "mean": float(np.mean(values)) if values else 0.0,
        }


def local_chain_caps(logical, multiplier=1.0):
    """Local heuristic based on the incident logical coupling magnitudes."""

    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Chain multiplier must be positive and finite")

    incident = {v: 0.0 for v in logical.variables}

    for u, v, bias in logical.iter_quadratic():
        incident[u] += abs(bias)
        incident[v] += abs(bias)

    return {v: multiplier * value for v, value in incident.items()}


def chain_strengths(logical, embedding, strength=None, prefactor=1.414,
                    relative_chain_multiplier=None):
    """
    Determine chain strengths using either explicit values or Ocean's
    uniform torque compensation.

    An optional local cap applies only to automatically calculated strengths.
    """

    if logical.vartype is not dimod.SPIN:
        raise ValueError("Chain strengths must be calculated from a SPIN BQM")

    variables = list(logical.variables)

    if strength is not None and relative_chain_multiplier is not None:
        raise ValueError("Explicit chain strengths cannot be combined with an automatic cap")

    # Explicit per-variable strengths.
    if isinstance(strength, Mapping):
        missing = set(variables) - set(strength)
        extra = set(strength) - set(variables)

        if missing or extra:
            raise EmbeddingError(
                f"Chain strength keys do not match logical variables. "
                f"Missing: {missing}, extra: {extra}"
            )

        values = {v: float(strength[v]) for v in variables}

        result = ChainStrengths(values, method="explicit_per_variable")

    # Explicit uniform strength.
    elif strength is not None:
        uniform = float(strength)
        values = {v: uniform for v in variables}

        result = ChainStrengths(values, method="explicit_uniform", uniform=uniform)

    # Automatically calculated strengths.
    else:
        if not np.isfinite(prefactor) or prefactor <= 0:
            raise ValueError("Uniform torque prefactor must be positive and finite")

        uniform = float(uniform_torque_compensation(
            logical, embedding=embedding, prefactor=prefactor
        ))

        values = {v: uniform for v in variables}
        capped = relative_chain_multiplier is not None

        if capped:
            caps = local_chain_caps(logical, relative_chain_multiplier)

            # An isolated variable has no incident coupling load.
            # Retain the uniform strength if it occupies a multi-qubit chain.
            values = {
                v: min(uniform, caps[v]) if caps[v] > 0 else uniform
                for v in variables
            }

        result = ChainStrengths(
            values, method="uniform_torque", uniform=uniform, capped=capped
        )

    # A single-qubit variable does not require a chain interaction.
    for v, value in result.values.items():
        if not np.isfinite(value) or value < 0:
            raise EmbeddingError(f"Invalid chain strength for {v!r}: {value}")

        if len(embedding[v]) > 1 and value == 0:
            raise EmbeddingError(f"Zero chain strength for multi-qubit variable {v!r}")

    return result


# ============================================================================
# 4. Embedded problem
# ============================================================================

@dataclass
class EmbeddedProblem:
    """
    An ideal physical Ising model and its relation to the logical problem.

    owner[q] gives the logical variable index associated with physical
    array position q.

    is_chain[k] identifies whether physical coupling k belongs to a chain.
    """

    logical: dimod.BinaryQuadraticModel
    physical: dimod.BinaryQuadraticModel

    embedding: dict
    variables: list

    ideal: IsingArrays
    owner: np.ndarray
    is_chain: np.ndarray

    strengths: ChainStrengths | None
    builder: str

    offset_difference: float = 0.0

    @classmethod
    def from_physical(cls, logical_bqm, physical_bqm, embedding, hardware,
                      strengths=None, builder="external"):
        """
        Accept a complete physical Hamiltonian from an external algorithm.

        No coefficient redistribution or chain-strength calculation occurs.
        """

        if not isinstance(physical_bqm, dimod.BinaryQuadraticModel):
            raise TypeError("Expected a physical BinaryQuadraticModel")

        if physical_bqm.vartype is not dimod.SPIN:
            raise EmbeddingError("The physical BQM must use SPIN variables")

        logical = logical_bqm.change_vartype(dimod.SPIN, inplace=False)
        physical = physical_bqm.copy()

        variables = list(logical.variables)
        embedding = validate_embedding(embedding, source_graph(logical), hardware.graph)

        # Match physical qubits to their logical variables.
        ownership = {}

        for i, v in enumerate(variables):
            for q in embedding[v]:
                ownership[q] = i

        expected = set(ownership)
        supplied = set(physical.variables)

        if expected != supplied:
            missing = expected - supplied
            extra = supplied - expected

            raise EmbeddingError(
                f"Physical BQM and embedding use different qubits. "
                f"Missing: {list(missing)[:5]}, extra: {list(extra)[:5]}"
            )

        # Check every physical interaction.
        for u, v, bias in physical.iter_quadratic():
            if not hardware.graph.has_edge(u, v):
                raise EmbeddingError(f"Physical coupler {(u, v)} is unavailable")

        ideal = IsingArrays.from_bqm(physical)

        owner = np.array([ownership[q] for q in ideal.labels], dtype=int)
        is_chain = owner[ideal.rows] == owner[ideal.cols]

        problem = cls(
            logical=logical,
            physical=physical,
            embedding=embedding,
            variables=variables,
            ideal=ideal,
            owner=owner,
            is_chain=is_chain,
            strengths=strengths,
            builder=builder,
        )

        problem.validate_chains()
        problem.offset_difference = problem.verify_equivalence()

        return problem

    # ------------------------------------------------------------------------
    # Physical chain verification
    # ------------------------------------------------------------------------

    def validate_chains(self):
        """
        Verify that the programmed ferromagnetic interactions actually
        connect every chain.

        Available hardware edges alone do not guarantee that the external
        builder has programmed the required interactions.
        """

        graph = nx.Graph()
        graph.add_nodes_from(self.ideal.labels)

        ar = self.ideal

        for k in np.flatnonzero(self.is_chain):
            u = ar.labels[ar.rows[k]]
            v = ar.labels[ar.cols[k]]

            if ar.J[k] > 0:
                raise EmbeddingError(f"Antiferromagnetic interaction inside chain: {(u, v)}")

            if ar.J[k] < 0:
                graph.add_edge(u, v)

        for v, chain in self.embedding.items():
            if len(chain) > 1 and not nx.is_connected(graph.subgraph(chain)):
                raise EmbeddingError(
                    f"Programmed chain for {v!r} is not ferromagnetically connected"
                )

    # ------------------------------------------------------------------------
    # Recover the effective logical Hamiltonian
    # ------------------------------------------------------------------------

    def effective_logical(self, ar=None):
        """
        Collapse intact physical chains into logical spins.

        An optional IsingArrays object can supply different coefficient
        values on the same physical structure.
        """

        if ar is None:
            ar = self.ideal

        if (
            ar.labels != self.ideal.labels
            or not np.array_equal(ar.rows, self.ideal.rows)
            or not np.array_equal(ar.cols, self.ideal.cols)
        ):
            raise ValueError("The supplied model has a different physical structure")

        n = len(self.variables)

        # Linear coefficients accumulate over each logical chain.
        h = np.bincount(self.owner, weights=ar.h, minlength=n)

        # Inter-chain couplings accumulate over each logical interaction.
        J = {}

        for k in np.flatnonzero(~self.is_chain):
            i = self.owner[ar.rows[k]]
            j = self.owner[ar.cols[k]]

            edge = (min(i, j), max(i, j))
            J[edge] = J.get(edge, 0.0) + ar.J[k]

        linear = {v: float(h[i]) for i, v in enumerate(self.variables)}

        quadratic = {
            (self.variables[i], self.variables[j]): float(bias)
            for (i, j), bias in J.items()
        }

        # Internal chain interactions are constant for intact chains.
        offset = float(ar.J[self.is_chain].sum())

        if ar is self.ideal:
            offset += float(self.physical.offset)

        return dimod.BinaryQuadraticModel.from_ising(linear, quadratic, offset)

    def verify_equivalence(self, rtol=1e-9, atol=1e-9):
        """
        Verify that intact chains recover the original logical coefficients.

        A constant energy difference is allowed and returned separately.
        """

        effective = self.effective_logical()

        def compare(expected, actual, label):
            if not np.isclose(expected, actual, rtol=rtol, atol=atol):
                raise EmbeddingError(
                    f"Inconsistent {label}: expected {expected:.12g}, "
                    f"recovered {actual:.12g}"
                )

        for v in self.variables:
            compare(
                self.logical.get_linear(v),
                effective.get_linear(v),
                f"linear bias of {v!r}",
            )

        # Check required logical interactions.
        for u, v, bias in self.logical.iter_quadratic():
            recovered = effective.get_quadratic(u, v, default=0.0)

            compare(bias, recovered, f"coupling {(u, v)}")

        # Detect interactions that were never present in the logical model.
        for u, v, bias in effective.iter_quadratic():
            expected = self.logical.get_quadratic(u, v, default=0.0)

            compare(expected, bias, f"coupling {(u, v)}")

        difference = float(effective.offset - self.logical.offset)

        if not np.isfinite(difference):
            raise EmbeddingError("Invalid energy offset")

        return difference

    # ------------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------------

    @property
    def n_logical(self):
        return len(self.variables)

    @property
    def n_physical(self):
        return self.ideal.n_qubits

    @property
    def n_chain_couplers(self):
        return int(np.count_nonzero(self.is_chain & (self.ideal.J != 0)))

    @property
    def n_problem_couplers(self):
        return int(np.count_nonzero(~self.is_chain & (self.ideal.J != 0)))

    def physical_chain_strengths(self):
        """Actual programmed chain magnitudes before hardware scaling."""

        strengths = {v: [] for v in self.variables}
        ar = self.ideal

        for k in np.flatnonzero(self.is_chain):
            if ar.J[k] != 0:
                v = self.variables[self.owner[ar.rows[k]]]
                strengths[v].append(float(-ar.J[k]))

        return strengths

    def footprint(self, hardware=None):
        target = hardware.graph if hardware is not None else None
        stats = embedding_footprint(self.embedding, target)

        stats.update({
            "builder": self.builder,
            "chain_couplers": self.n_chain_couplers,
            "problem_couplers": self.n_problem_couplers,
            "offset_difference": self.offset_difference,
            "chain_strengths": self.strengths.summary() if self.strengths else None,
        })

        return stats


# ============================================================================
# 5. Physical model construction
# ============================================================================

def build_embedding(logical_bqm, hardware, embedding, chain_strength=None,
                    prefactor=1.414, relative_chain_multiplier=None, builder=None):
    """
    Construct the ideal physical Hamiltonian from an embedding.

    The default builder is Ocean's embed_bqm.

    A custom builder must accept:

        builder(logical_spin, embedding, target_graph, chain_strength=...)

    and return a physical SPIN BQM.

    For an already constructed physical BQM, use
    EmbeddedProblem.from_physical() directly.
    """

    logical = logical_bqm.change_vartype(dimod.SPIN, inplace=False)

    # Zero interactions carry no logical information and should not introduce
    # additional embedding requirements.
    for u, v, bias in list(logical.iter_quadratic()):
        if bias == 0:
            logical.remove_interaction(u, v)

    embedding = validate_embedding(embedding, source_graph(logical), hardware.graph)

    # Calculate or validate the requested chain strengths.
    strengths = chain_strengths(
        logical, embedding, chain_strength,
        prefactor=prefactor,
        relative_chain_multiplier=relative_chain_multiplier,
    )

    # Keep the uniform case as a scalar for custom builder compatibility.
    if strengths.uniform is not None and not strengths.capped:
        requested = strengths.uniform
    else:
        requested = strengths.values.copy()

    # Construct the physical BQM.
    if builder is None:
        builder = embed_bqm
        builder_name = "dwave.embed_bqm"
    else:
        if not callable(builder):
            raise TypeError("The embedding builder must be callable")

        builder_name = getattr(builder, "__name__", type(builder).__name__)

    physical = builder(
        logical.copy(), embedding.copy(), hardware.graph,
        chain_strength=requested,
    )

    return EmbeddedProblem.from_physical(
        logical_bqm=logical,
        physical_bqm=physical,
        embedding=embedding,
        hardware=hardware,
        strengths=strengths,
        builder=builder_name,
    )


# ============================================================================
# 6. Small standalone checks
# ============================================================================

if __name__ == "__main__":

    hw = Hardware.ideal_zephyr(m=2)

    print(hw.summary())

    # Choose three connected qubits from the hardware.
    middle = next(q for q in hw.graph if hw.graph.degree[q] >= 2)
    left, right = list(hw.graph[middle])[:2]

    logical = dimod.BinaryQuadraticModel.from_ising(
        {"x": 0.8, "y": -0.5},
        {("x", "y"): 1.2},
    )

    embedding = {
        "x": [left, middle],
        "y": [right],
    }

    # ------------------------------------------------------------------------
    # Standard embedding
    # ------------------------------------------------------------------------

    problem = build_embedding(logical, hw, embedding, chain_strength=2.0)

    print("\nStandard embedding")
    print("Logical variables:", problem.variables)
    print("Physical qubits:", problem.ideal.labels)
    print("Physical fields:", problem.ideal.h)
    print("Physical couplings:", problem.ideal.J)
    print("Chain mask:", problem.is_chain)
    print("Footprint:", problem.footprint(hw))

    assert problem.n_logical == 2
    assert problem.n_physical == 3
    assert problem.n_chain_couplers == 1

    assert np.allclose(problem.ideal.J[problem.is_chain], -2.0)

    # ------------------------------------------------------------------------
    # External physical model with unequal coefficient distribution
    # ------------------------------------------------------------------------

    physical = dimod.BinaryQuadraticModel.from_ising(
        {left: 0.2, middle: 0.6, right: -0.5},
        {
            (left, middle): -2.0,
            (middle, right): 1.2,
        },
        offset=2.0,
    )

    external = EmbeddedProblem.from_physical(
        logical, physical, embedding, hw
    )

    recovered = external.effective_logical()

    print("\nExternally constructed physical problem")
    print("Recovered logical fields:", dict(recovered.linear))
    print("Recovered logical couplings:", dict(recovered.quadratic))
    print("Energy offset difference:", external.offset_difference)

    assert np.isclose(recovered.get_linear("x"), 0.8)
    assert np.isclose(recovered.get_quadratic("x", "y"), 1.2)
    assert np.isclose(external.offset_difference, 0.0)

    # ------------------------------------------------------------------------
    # Compare the energies of all four intact logical states
    # ------------------------------------------------------------------------

    print("\nIntact-chain energy comparison")

    for x in (-1, 1):
        for y in (-1, 1):
            logical_state = {"x": x, "y": y}
            physical_state = {left: x, middle: x, right: y}

            e_logical = logical.energy(logical_state)
            e_physical = physical.energy(physical_state)

            print(f"x={x:2d}, y={y:2d}    logical={e_logical:6.2f}    physical={e_physical:6.2f}")

            assert np.isclose(e_logical, e_physical)

    # ------------------------------------------------------------------------
    # Explicit per-variable chain strengths
    # ------------------------------------------------------------------------

    strengths = {"x": 3.0, "y": 1.0}

    problem = build_embedding(logical, hw, embedding, chain_strength=strengths)

    assert np.allclose(problem.ideal.J[problem.is_chain], -3.0)

    print("\nPer-variable chain strengths passed")

    # ------------------------------------------------------------------------
    # Reject an incorrectly distributed logical coefficient
    # ------------------------------------------------------------------------

    incorrect = physical.copy()
    incorrect.set_linear(left, 0.4)

    try:
        EmbeddedProblem.from_physical(logical, incorrect, embedding, hw)

    except EmbeddingError as exc:
        print("\nIncorrect physical model rejected:", exc)

    else:
        raise AssertionError("Incorrect coefficient distribution was accepted")

    # ------------------------------------------------------------------------
    # Reject overlapping chains
    # ------------------------------------------------------------------------

    invalid = {
        "x": [left, middle],
        "y": [middle, right],
    }

    try:
        validate_embedding(invalid, source_graph(logical), hw.graph)

    except EmbeddingError as exc:
        print("Overlapping chains rejected:", exc)

    else:
        raise AssertionError("Overlapping chains were accepted")

    print("\nAll embedding checks passed.")