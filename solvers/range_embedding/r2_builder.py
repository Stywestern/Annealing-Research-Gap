"""r2: builder. Turns a logical problem and an embedding into the Ising model programmed on the qubits.

  place_pieces            level procedure (or the standard even split) and WHERE every piece goes
  check_programmed        sum rules S1/S2 and the level cap, as a list of violations
  build_target_bqm        the embedded model: pieces on qubits and couplers plus ferromagnetic chain couplers -J_F
  chain_needs             a-priori bound on the chain bond each chain needs, from the placed pieces alone (no solution)
  a_priori_chain_strengths  one chain strength per chain: alpha * need, between floor * psi and kappa * psi
  build                   everything in one call, returns (bqm, info)
  embed_bqm_range_aware   drop-in for dwave.embedding.embed_bqm, so EmulatedQPU.sample can switch with one line

Placement rule: when a coefficient uses fewer couplers (or qubits) than the pair (or chain) has, it goes on the
least loaded ones, heaviest coefficients first. This keeps the load per qubit (|h| + sum |J|) even instead of
stacking pieces on a few qubits. With placement="chain_aware" the load of a qubit is weighed by 1 / (chain couplers
at that qubit): a qubit held by few chain couplers breaks away more easily, so it should carry less.

Chain strength. A piece S of a chain can flip away from the rest of the chain only if the problem terms on S gain more
than the bonds that get cut cost. The gain is at most load(S) (|h| + sum |J| of the pieces on S, all pulls aligned);
cutting costs 2 * J_C per cut bond. So a chain is safe against every break when J_C >= max over S of load(S) / cut(S).
This needs only the placed pieces, not a solution: chain_rule="a_priori" sets it for every chain, scaled by alpha (1 keeps
the guarantee, below 1 trusts that not all pulls align) and kept between floor * psi and kappa * psi (the device range).

Run the checks at the bottom with `python r2_builder.py` from this folder, or `python -m range_embedding.r2_builder`.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx
import numpy as np

try:
    from .r1_core import (Embedding, LogicalProblem, Ratios, Structure, demands, psi_star)
except ImportError:                                  # run directly as a script inside the package folder
    from r1_core import (Embedding, LogicalProblem, Ratios, Structure, demands, psi_star)


# ------------------------------------------------------------------------------------------------ pieces
@dataclass(frozen=True, eq=False)
class Programmed:
    """Signed pieces placed on the hardware. Only qubits and couplers that carry a piece appear."""
    h: dict                   # qubit -> field piece
    J: dict                   # (u, v) -> coupling piece, orientation as in Structure.couplers
    level: float | None       # None for the even split

    def psi(self, rho: float) -> float:
        """Largest piece on the common scale (fields divided by rho)."""
        jmax = max((abs(x) for x in self.J.values()), default=0.0)
        hmax = max((abs(x) for x in self.h.values()), default=0.0)
        return max(jmax, hmax / rho)

    def qubit_loads(self) -> dict:
        """load[u] = |h_u| + sum of |J_uv| over the problem couplers of u."""
        load = {q: abs(x) for q, x in self.h.items()}
        for (u, v), x in self.J.items():
            load[u] = load.get(u, 0.0) + abs(x)
            load[v] = load.get(v, 0.0) + abs(x)
        return load


def place_pieces(problem: LogicalProblem, structure: Structure, rho: float, level: float | None = None,
                 weights: dict | None = None) -> Programmed:
    """level=None: every coefficient is shared evenly over all couplers of its pair / all qubits of its chain.
    level=M: a coefficient gets only as many pieces as M demands (the embedding must meet M).
    weights: {qubit: factor} applied to the load of a qubit when choosing where a piece goes (default 1 for all)."""
    w = weights or {}
    if level is None:
        j_count, h_count = structure.multiplicity, structure.lengths
    else:
        d, t = demands(problem, level, rho)
        if not (np.all(structure.multiplicity >= d) and np.all(structure.lengths >= t)):
            raise ValueError(f"embedding does not meet level {level}: psi_star is {psi_star(problem, structure, rho)}")
        j_count, h_count = d, t

    load = {q: 0.0 for chain in structure.chains for q in chain}
    J, h = {}, {}

    # couplings first, heaviest first, so the heavy ones get the emptiest couplers
    for k in np.argsort(-np.abs(problem.J), kind="stable"):
        count = int(j_count[k])
        piece = float(problem.J[k]) / count
        pairs = structure.couplers[k]
        if count < len(pairs):
            pairs = sorted(pairs, key=lambda uv: load[uv[0]] * w.get(uv[0], 1.0) + load[uv[1]] * w.get(uv[1], 1.0))[:count]
        for u, v in pairs:
            J[(u, v)] = piece
            load[u] += abs(piece)
            load[v] += abs(piece)

    # then the fields, on the least loaded qubits of each chain
    for i in np.argsort(-np.abs(problem.h), kind="stable"):
        if problem.h[i] == 0.0:
            continue
        count = int(h_count[i])
        piece = float(problem.h[i]) / count
        qubits = structure.chains[i]
        if count < len(qubits):
            qubits = sorted(qubits, key=lambda q: load[q] * w.get(q, 1.0))[:count]
        for q in qubits:
            h[q] = piece
            load[q] += abs(piece)

    return Programmed(h=h, J=J, level=level)


def check_programmed(problem: LogicalProblem, structure: Structure, prog: Programmed, rho: float,
                     tol: float = 1e-9) -> list:
    """Violations of the sum rules (S1 fields, S2 couplings) and of the level cap. Empty list means all is well."""
    errors = []

    for i, chain in enumerate(structure.chains):
        total = sum(prog.h.get(q, 0.0) for q in chain)
        if abs(total - problem.h[i]) > tol * max(1.0, abs(problem.h[i])):
            errors.append(f"S1 violated for {problem.variables[i]!r}: pieces sum to {total}, field is {problem.h[i]}")

    allowed = set()
    for k, pairs in enumerate(structure.couplers):
        allowed.update(pairs)
        total = sum(prog.J.get(uv, 0.0) for uv in pairs)
        if abs(total - problem.J[k]) > tol * max(1.0, abs(problem.J[k])):
            a, b = problem.edges[k]
            errors.append(f"S2 violated for ({problem.variables[a]!r}, {problem.variables[b]!r}): "
                          f"pieces sum to {total}, coupling is {problem.J[k]}")

    stray = [uv for uv in prog.J if uv not in allowed]
    if stray:
        errors.append(f"coupling pieces on couplers that belong to no logical edge: {stray[:3]}")

    if prog.level is not None:
        if any(abs(x) > prog.level * (1 + tol) for x in prog.J.values()):
            errors.append(f"a coupling piece exceeds the level {prog.level}")
        if any(abs(x) > rho * prog.level * (1 + tol) for x in prog.h.values()):
            errors.append(f"a field piece exceeds rho * level = {rho * prog.level}")
    return errors


# ---------------------------------------------------------------------------------------------- embedded model
def chain_coupler_list(graph: nx.Graph, chain: tuple, mode: str = "all") -> list:
    """Couplers that get the ferromagnetic value. "all": every coupler between two qubits of the chain (what dwave's
    embed_bqm does, so this is the baseline); "tree": only a spanning tree of the chain (the 'chains are paths'
    assumption of the formulation)."""
    if mode == "all":
        return list(graph.subgraph(chain).edges)
    if mode == "tree":
        return list(nx.bfs_edges(graph.subgraph(chain), chain[0])) if len(chain) > 1 else []
    raise ValueError("chain_couplers must be 'tree' or 'all'")


def chain_degree_weights(structure: Structure, graph: nx.Graph, chain_couplers: str = "all") -> dict:
    """{qubit: 1 / number of chain couplers at the qubit} (1 when it has none): the placement weight of "chain_aware"."""
    weights = {}
    for chain in structure.chains:
        degree = {q: 0 for q in chain}
        for u, v in chain_coupler_list(graph, chain, chain_couplers):
            degree[u] += 1
            degree[v] += 1
        weights.update({q: 1.0 / max(d, 1) for q, d in degree.items()})
    return weights


def _chain_subsets(length: int, rng) -> np.ndarray:
    """Boolean rows: the proper non-empty subsets of a chain (all of them up to length 10, else singles, complements of
    singles and random ones)."""
    if length <= 10:
        return ((np.arange(1, 2 ** length - 1)[:, None] >> np.arange(length)) & 1).astype(bool)
    random = rng.random((300, length)) < rng.random((300, 1))
    keep = random.any(axis=1) & ~random.all(axis=1)
    return np.vstack([np.eye(length, dtype=bool), ~np.eye(length, dtype=bool), random[keep]])


def chain_needs(structure: Structure, graph: nx.Graph, prog: Programmed, chain_couplers: str = "all", seed: int = 0) -> np.ndarray:
    """Per chain (order of structure.chains): max over proper subsets S of load(S) / (chain couplers between S and the rest).
    A chain whose bonds are at least this strong cannot lower its energy by letting any piece of it flip away, whatever
    the other spins are. Chains of one qubit need nothing (0)."""
    loads = prog.qubit_loads()
    rng = np.random.default_rng(seed)
    needs = np.zeros(len(structure.chains))
    for i, chain in enumerate(structure.chains):
        if len(chain) < 2:
            continue
        index = {q: k for k, q in enumerate(chain)}
        link = np.zeros((len(chain), len(chain)))
        for u, v in chain_coupler_list(graph, chain, chain_couplers):
            link[index[u], index[v]] = link[index[v], index[u]] = 1.0
        subsets = _chain_subsets(len(chain), rng).astype(float)
        load = np.array([loads.get(q, 0.0) for q in chain])
        cut = np.einsum("ki,ij,kj->k", subsets, link, 1.0 - subsets)
        cutting = cut > 0
        if cutting.any():
            needs[i] = float((subsets[cutting] @ load / cut[cutting]).max())
    return needs


def a_priori_chain_strengths(needs: np.ndarray, psi: float, ratios: Ratios, alpha: float = 1.0, floor: float = 1.0) -> np.ndarray:
    """J_C = alpha * need_C, never below floor * psi (a chain is at least as strong as the largest coefficient) and never
    above kappa * psi (what the chain range allows without lowering the scale)."""
    return np.clip(alpha * np.asarray(needs, dtype=float), floor * psi, ratios.kappa * psi)


def build_target_bqm(structure: Structure, graph: nx.Graph, prog: Programmed, chain_strength,
                     offset: float = 0.0, chain_couplers: str = "all"):
    """Spin model on the qubits: placed pieces plus the chain couplers set to -chain_strength.
    Every chain qubit is a variable, also those whose field is zero. As in dwave's embed_bqm, the offset is raised by
    chain_strength per chain coupler, so a state with intact chains has exactly the logical energy.
    chain_strength is one number for all chains or one number per chain (order of structure.chains)."""
    import dimod

    linear = {q: 0.0 for chain in structure.chains for q in chain}
    linear.update(prog.h)

    strengths = np.broadcast_to(np.asarray(chain_strength, dtype=float), (len(structure.chains),))
    quadratic = dict(prog.J)
    for i, chain in enumerate(structure.chains):
        for u, v in chain_coupler_list(graph, chain, chain_couplers):
            quadratic[(u, v)] = -float(strengths[i])
            offset += float(strengths[i])

    return dimod.BinaryQuadraticModel.from_ising(linear, quadratic, offset)


def build(logical_bqm, embedding: dict, target_graph: nx.Graph, ratios: Ratios = Ratios(), *, split: str = "level",
          level: float | None = None, f: float = 1.0, chain_strength: float | dict | None = None,
          chain_couplers: str = "all", chain_rule: str = "uniform", alpha: float = 1.0, floor: float = 1.0,
          placement: str = "load"):
    """Returns (embedded spin bqm, info dict).
    split="level" : level procedure at `level`; level=None means the embedding's own optimum psi_star
    split="even"  : standard even split over all couplers / qubits (the baseline)
    chain strength, first that applies:
        chain_strength given: a number (all chains) or {variable: strength}
        chain_rule="a_priori": one strength per chain, alpha * (a-priori need of the chain), between floor * psi and kappa * psi
        otherwise: f * psi for all chains  (psi = largest piece on the common scale)
    placement="load" : a piece goes on the least loaded qubits / couplers;  "chain_aware": load weighed by 1 / chain couplers."""
    if split not in ("level", "even"):
        raise ValueError("split must be 'level' or 'even'")
    if chain_rule not in ("uniform", "a_priori"):
        raise ValueError("chain_rule must be 'uniform' or 'a_priori'")
    if placement not in ("load", "chain_aware"):
        raise ValueError("placement must be 'load' or 'chain_aware'")

    spin = logical_bqm.change_vartype("SPIN", inplace=False)
    problem = LogicalProblem.from_bqm(spin)
    structure = Embedding.from_dict(embedding).structure(problem, target_graph)

    psi_opt = psi_star(problem, structure, ratios.rho)
    used_level = None if split == "even" else (psi_opt if level is None else level)

    weights = chain_degree_weights(structure, target_graph, chain_couplers) if placement == "chain_aware" else None
    prog = place_pieces(problem, structure, ratios.rho, used_level, weights=weights)
    errors = check_programmed(problem, structure, prog, ratios.rho)
    if errors:
        raise RuntimeError("builder produced an inconsistent model: " + "; ".join(errors[:3]))

    psi = prog.psi(ratios.rho)
    needs = chain_needs(structure, target_graph, prog, chain_couplers)
    if isinstance(chain_strength, Mapping):
        j_f = np.array([float(chain_strength[problem.variables[i]]) for i in range(problem.n)])
    elif chain_strength is not None:
        j_f = float(chain_strength)
    elif chain_rule == "a_priori":
        j_f = a_priori_chain_strengths(needs, psi, ratios, alpha, floor)
    else:
        j_f = f * psi
    bqm = build_target_bqm(structure, target_graph, prog, j_f, offset=spin.offset, chain_couplers=chain_couplers)

    per_chain = np.broadcast_to(np.asarray(j_f, dtype=float), (problem.n,))
    loads = prog.qubit_loads()
    max_load = max(loads.values(), default=0.0)
    if np.ndim(j_f) == 0:
        load_ratio = max_load / j_f if j_f > 0 else float("nan")
    else:
        load_ratio = max((max(loads.get(q, 0.0) for q in chain) / per_chain[i] for i, chain in enumerate(structure.chains) if len(chain) > 1),
                         default=0.0)
    multi = np.array([len(chain) > 1 for chain in structure.chains])
    info = {"split": split, "level": used_level, "psi_star": psi_opt, "psi": psi, "chain_strength": float(per_chain.max()),
            "chain_strengths": {problem.variables[i]: float(per_chain[i]) for i in range(problem.n)},
            "chain_rule": "explicit" if chain_strength is not None else chain_rule, "placement": placement,
            "chain_needs": {problem.variables[i]: float(needs[i]) for i in range(problem.n)},
            "n_chains_need_above_range": int(np.sum(multi & (needs > ratios.kappa * psi * (1 + 1e-12)))),
            "n_qubits": structure.n_qubits, "n_field_pieces": len(prog.h), "n_coupling_pieces": len(prog.J),
            "max_load": max_load, "max_load_over_chain_strength": load_ratio}
    return bqm, info


def embed_bqm_range_aware(logical_bqm, embedding: dict, target_adjacency: nx.Graph, chain_strength: float | dict | None = None,
                          *, ratios: Ratios = Ratios(), split: str = "level", level: float | None = None,
                          f: float = 1.0, chain_couplers: str = "all", chain_rule: str = "uniform", alpha: float = 1.0,
                          floor: float = 1.0, placement: str = "load"):
    """Same call shape as dwave.embedding.embed_bqm(bqm, embedding, target_adjacency, chain_strength=...),
    so in EmulatedQPU.sample the line `embedded = embed_bqm(logical_spin, embedding, self.hw.graph, chain_strength=...)`
    can be swapped for this function. Returns only the model; use build() to also get the info dict."""
    bqm, _ = build(logical_bqm, embedding, target_adjacency, ratios, split=split, level=level, f=f,
                   chain_strength=chain_strength, chain_couplers=chain_couplers, chain_rule=chain_rule, alpha=alpha,
                   floor=floor, placement=placement)
    return bqm


# ================================================================================================ checks
def _run_checks():
    import dimod

    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    def raises_value(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    def inside_chain_pairs(bqm, embedding):
        """Couplers of the embedded model whose two qubits belong to the same chain."""
        owner = {q: v for v, chain in embedding.items() for q in chain}
        return {frozenset(k) for k in bqm.quadratic if owner[k[0]] == owner[k[1]]}

    def same_bqm(a, b, tol=1e-9):
        """Equal variables, fields, couplers (chain couplers included) and offset. Returns (bool, reason)."""
        la, lb = dict(a.linear), dict(b.linear)
        qa = {frozenset(k): v for k, v in a.quadratic.items()}
        qb = {frozenset(k): v for k, v in b.quadratic.items()}
        if set(la) != set(lb):
            return False, "different variable sets"
        if any(abs(la[v] - lb[v]) > tol * max(1.0, abs(lb[v])) for v in la):
            return False, "different fields"
        if set(qa) != set(qb):
            return False, f"different coupler sets ({len(qa)} vs {len(qb)})"
        if any(abs(qa[k] - qb[k]) > tol * max(1.0, abs(qb[k])) for k in qa):
            return False, "different coupler values"
        if abs(a.offset - b.offset) > tol * max(1.0, abs(b.offset)):
            return False, f"different offset ({a.offset} vs {b.offset})"
        return True, ""

    def chains_are_trees(bqm, embedding):
        """Every chain is joined by exactly len-1 chain couplers that connect it."""
        pairs = inside_chain_pairs(bqm, embedding)
        for chain in embedding.values():
            g = nx.Graph()
            g.add_nodes_from(chain)
            g.add_edges_from(tuple(p) for p in pairs if next(iter(p)) in chain)
            if g.number_of_edges() != len(chain) - 1 or not nx.is_connected(g):
                return False
        return True

    def energies_match(logical, embedded, embedding, rng, n=40):
        """With intact chains the embedded energy must equal the logical energy (the offset compensates the chain couplers)."""
        for _ in range(n):
            s = {v: int(rng.choice([-1, 1])) for v in logical.variables}
            target = {q: s[v] for v, chain in embedding.items() for q in chain}
            if abs(embedded.energy(target) - logical.energy(s)) > 1e-7 * max(1.0, abs(logical.energy(s))):
                return False
        return True

    # ------------------------------------------------------------------------------------------ hand case
    # Same hand case as r1: spins a (h=8) and b (h=1), J_ab = 6, chains {0,1} and {2,3}, couplers (0,2) and (1,3).
    graph = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3)])
    logical = dimod.BinaryQuadraticModel.from_ising({"a": 8.0, "b": 1.0}, {("a", "b"): 6.0}, 0.5)
    embedding = {"a": [0, 1], "b": [2, 3]}
    ratios = Ratios(rho=4.0, kappa=2.0)
    problem = LogicalProblem.from_bqm(logical)
    structure = Embedding.from_dict(embedding).structure(problem, graph)

    section("1. Placement on the hand case (expected pieces worked out by hand)")
    p3 = place_pieces(problem, structure, ratios.rho, 3.0)
    check("level 3: both couplers carry 3", p3.J == {(0, 2): 3.0, (1, 3): 3.0}, str(p3.J))
    check("level 3: each field sits whole on one qubit, 8 on qubit 0 and 1 on qubit 2", p3.h == {0: 8.0, 2: 1.0}, str(p3.h))
    check("level 3: psi of the pieces is 3", np.isclose(p3.psi(ratios.rho), 3.0))

    p6 = place_pieces(problem, structure, ratios.rho, 6.0)
    check("level 6: one coupler carries all 6", p6.J == {(0, 2): 6.0}, str(p6.J))
    check("level 6: fields go to the empty qubits 1 and 3 (load balancing)", p6.h == {1: 8.0, 3: 1.0}, str(p6.h))

    pe = place_pieces(problem, structure, ratios.rho)
    check("even split: couplers 3 and 3, fields 4,4 and 0.5,0.5",
          pe.J == {(0, 2): 3.0, (1, 3): 3.0} and pe.h == {0: 4.0, 1: 4.0, 2: 0.5, 3: 0.5}, f"{pe.J} {pe.h}")
    check("even-split loads are [7, 7, 3.5, 3.5]", [pe.qubit_loads()[q] for q in range(4)] == [7.0, 7.0, 3.5, 3.5])

    try:
        place_pieces(problem, structure, ratios.rho, 2.9)
        check("level 2.9 refused", False)
    except ValueError:
        check("level 2.9 refused", True)

    section("2. Sum rules and level cap")
    for name, p in (("level 3", p3), ("level 6", p6), ("even", pe)):
        check(f"{name}: check_programmed finds nothing", check_programmed(problem, structure, p, ratios.rho) == [],
              str(check_programmed(problem, structure, p, ratios.rho)))

    broken = Programmed(h=dict(p3.h), J={(0, 2): 3.0, (1, 3): 2.0}, level=3.0)
    check("broken coupling piece is caught (S2)", any("S2" in e for e in check_programmed(problem, structure, broken, ratios.rho)))
    broken = Programmed(h={0: 7.0, 2: 1.0}, J=dict(p3.J), level=3.0)
    check("broken field piece is caught (S1)", any("S1" in e for e in check_programmed(problem, structure, broken, ratios.rho)))
    broken = Programmed(h=dict(p3.h), J={(0, 2): 6.0}, level=3.0)
    check("piece above the level is caught", any("exceeds" in e for e in check_programmed(problem, structure, broken, ratios.rho)))

    section("3. Embedded model on the hand case")
    bqm, info = build(logical, embedding, graph, ratios, split="level", level=3.0, f=1.0)
    check("chain strength is f * psi = 3", np.isclose(info["chain_strength"], 3.0), str(info))
    check("chain couplers are -J_F", bqm.get_quadratic(0, 1) == -3.0 and bqm.get_quadratic(2, 3) == -3.0)
    check("problem couplers and fields placed", bqm.get_quadratic(0, 2) == 3.0 and bqm.get_linear(0) == 8.0
          and bqm.get_linear(1) == 0.0 and bqm.get_linear(2) == 1.0)
    check("offset = logical offset + J_F per chain coupler (0.5 + 3*2), as in dwave embed_bqm", bqm.offset == 6.5, str(bqm.offset))
    rng = np.random.default_rng(1)
    for split in ("level", "even"):
        b, i = build(logical, embedding, graph, ratios, split=split)
        check(f"{split}: intact chains give exactly the logical energy", energies_match(logical, b, embedding, rng))
    check("explicit chain_strength overrides f", np.isclose(build(logical, embedding, graph, ratios, chain_strength=7.0)[1]["chain_strength"], 7.0))
    wrapped = embed_bqm_range_aware(logical, embedding, graph, chain_strength=5.0, ratios=ratios, split="even")
    check("embed_bqm_range_aware has the embed_bqm call shape and returns a bqm",
          isinstance(wrapped, dimod.BinaryQuadraticModel) and wrapped.get_quadratic(0, 1) == -5.0)

    # ------------------------------------------------------------------------------ against dwave and Zephyr
    section("4. Real hardware graph and comparison with dwave embed_bqm (needs dwave_networkx, minorminer, dwave-system)")
    try:
        import dwave_networkx as dnx
        import minorminer
        from dwave.embedding import embed_bqm
    except ImportError as exc:
        print(f"skipped: {exc}")
    else:
        zep = dnx.zephyr_graph(2, 3)

        k = np.array([1, 2, 4, 8, 1, 2, 4, 3, 1, 2, 4, 8])
        opf = dimod.BinaryQuadraticModel.from_ising(
            {i: 675.0 * k[i] for i in range(12)},
            {(i, j): 225.0 * k[i] * k[j] for i in range(12) for j in range(i + 1, 12)})
        rng = np.random.default_rng(0)
        rand = dimod.BinaryQuadraticModel.from_ising(
            {i: rng.normal() * 50 for i in range(8)},
            {(i, j): rng.normal() * 100 for i in range(8) for j in range(i + 1, 8)})

        for name, lg in (("opf-like K12", opf), ("random K8", rand)):
            prob = LogicalProblem.from_bqm(lg)
            print(f"\n{name}")
            print(f"{'seed':>4} {'q':>3} {'psi*':>9} {'maxload even':>12} {'maxload lvl':>11} {'ld/J_F even':>11} {'ld/J_F lvl':>10}")

            failed = []                                  # names of sub-checks that failed, with the seed
            for seed in range(6):
                raw = minorminer.find_embedding(list(prob.graph().edges), zep, random_seed=seed)
                emb = {prob.variables[v]: tuple(c) for v, c in raw.items()}

                b_even, i_even = build(lg, emb, zep, ratios, split="even")
                b_lvl, i_lvl = build(lg, emb, zep, ratios, split="level")
                b_tree, i_tree = build(lg, emb, zep, ratios, split="level", chain_couplers="tree")
                b_dw = embed_bqm(lg, emb, zep, chain_strength=i_even["chain_strength"])

                # even split must be identical to dwave's embed_bqm: fields, all couplers, offset
                same, why = same_bqm(b_even, b_dw)
                if not same:
                    failed.append(f"seed {seed}: even split vs dwave ({why})")

                # the "tree" option must give spanning trees
                if not chains_are_trees(b_tree, emb):
                    failed.append(f"seed {seed}: chain_couplers='tree' is not a spanning tree")

                # the level procedure must reach psi_star and keep the logical energies for intact chains
                if not np.isclose(i_lvl["psi"], i_lvl["psi_star"], rtol=1e-9):
                    failed.append(f"seed {seed}: psi {i_lvl['psi']} != psi_star {i_lvl['psi_star']}")
                if not energies_match(lg, b_lvl, emb, rng):
                    failed.append(f"seed {seed}: energies, all chain couplers")
                if not energies_match(lg, b_tree, emb, rng):
                    failed.append(f"seed {seed}: energies, tree chain couplers")

                # every level the embedding meets must satisfy the sum rules and the cap
                st = Embedding.from_dict(emb).structure(prob, zep)
                for lvl in (i_lvl["psi_star"], 1.5 * i_lvl["psi_star"], 3 * i_lvl["psi_star"]):
                    errs = check_programmed(prob, st, place_pieces(prob, st, ratios.rho, lvl), ratios.rho)
                    if errs:
                        failed.append(f"seed {seed}: level {lvl:.1f}: {errs[0]}")

                print(f"{seed:>4} {i_lvl['n_qubits']:>3} {i_lvl['psi_star']:>9.1f} {i_even['max_load']:>12.1f} "
                      f"{i_lvl['max_load']:>11.1f} {i_even['max_load_over_chain_strength']:>11.2f} "
                      f"{i_lvl['max_load_over_chain_strength']:>10.2f}")
            check(f"{name}: matches dwave embed_bqm, reaches psi_star, energies and sum rules hold", not failed,
                  "; ".join(failed[:4]))

    # ------------------------------------------------------------------------------ a-priori chain strengths
    section("5. A-priori chain strengths (hand case, then a brute-force proof of the guarantee on a triangle in a 6-cycle)")
    import itertools

    needs = chain_needs(structure, graph, p3)
    check("hand case, level 3: needs are 11 (qubit 0 carries 8 + 3 behind one bond) and 4", np.allclose(needs, [11.0, 4.0]), str(needs))
    info_ap = build(logical, embedding, graph, ratios, chain_rule="a_priori")[1]
    check("a-priori strengths: need 11 is capped at kappa * psi = 6, need 4 passes unchanged, one chain above the range",
          info_ap["chain_strengths"] == {"a": 6.0, "b": 4.0} and info_ap["n_chains_need_above_range"] == 1, str(info_ap["chain_strengths"]))
    b_ap = build(logical, embedding, graph, ratios, chain_rule="a_priori")[0]
    check("each chain coupler carries its own chain's strength; intact chains keep the logical energy",
          b_ap.get_quadratic(0, 1) == -6.0 and b_ap.get_quadratic(2, 3) == -4.0 and energies_match(logical, b_ap, embedding, rng))
    low = build(logical, embedding, graph, ratios, chain_rule="a_priori", alpha=0.1)[1]["chain_strengths"]
    check("alpha 0.1: both needs fall below floor * psi = 3, so both chains get the floor", low == {"a": 3.0, "b": 3.0}, str(low))
    mapped, _ = build(logical, embedding, graph, ratios, chain_strength={"a": 5.0, "b": 7.0})
    check("a dict chain_strength sets each chain; the offset is the logical offset plus the strengths of all chain couplers",
          mapped.get_quadratic(0, 1) == -5.0 and mapped.get_quadratic(2, 3) == -7.0 and mapped.offset == 12.5
          and energies_match(logical, mapped, embedding, rng), str(mapped.offset))
    check("chain_degree_weights: one chain coupler at each qubit of the hand case, so every weight is 1",
          chain_degree_weights(structure, graph) == {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0})
    wrapped_ap = embed_bqm_range_aware(logical, embedding, graph, {"a": 5.0, "b": 7.0}, ratios=ratios, placement="chain_aware")
    check("embed_bqm_range_aware takes a dict chain strength and the placement option", wrapped_ap.get_quadratic(2, 3) == -7.0)
    check("bad options are refused", all(raises_value(lambda kw=kw: build(logical, embedding, graph, ratios, **kw))
                                         for kw in ({"chain_rule": "x"}, {"placement": "x"}, {"split": "x"})))

    # The guarantee: with alpha = 1, floor 0 and no cap, no single qubit of any chain can lower the energy by flipping alone,
    # for every logical state (intact chains) and random coefficients. Chains here have two qubits, so these are all subsets.
    cycle = nx.cycle_graph(6)
    chains3 = {"a": [0, 1], "b": [2, 3], "c": [4, 5]}
    wide = Ratios(rho=4.0, kappa=1e6)
    gen = np.random.default_rng(5)
    violations = []
    for trial in range(20):
        tri = dimod.BinaryQuadraticModel.from_ising(
            {v: float(gen.normal() * 10) for v in "abc"},
            {("a", "b"): float(gen.normal() * 20), ("b", "c"): float(gen.normal() * 20), ("a", "c"): float(gen.normal() * 20)})
        for placement in ("load", "chain_aware"):
            model, _ = build(tri, chains3, cycle, wide, chain_rule="a_priori", alpha=1.0, floor=0.0, placement=placement)
            for spins in itertools.product((-1, 1), repeat=3):
                state = {q: s for (v, ch), s in zip(chains3.items(), spins) for q in ch}
                e0 = model.energy(state)
                for q in range(6):
                    flipped = dict(state)
                    flipped[q] = -flipped[q]
                    if model.energy(flipped) < e0 - 1e-9:
                        violations.append((trial, placement, spins, q))
    check("a-priori strengths at alpha = 1 make every intact-chain state immune to single-qubit breaks (20 problems, 8 states, both placements)",
          not violations, str(violations[:2]))

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()