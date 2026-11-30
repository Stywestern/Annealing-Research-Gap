"""r2: builder. Turns a logical problem and an embedding into the Ising model programmed on the qubits.

  place_pieces            level procedure (or the standard even split) and WHERE every piece goes
  check_programmed        sum rules S1/S2 and the level cap, as a list of violations
  build_target_bqm        the embedded model: pieces on qubits and couplers plus ferromagnetic chain couplers -J_F
  build                   everything in one call, returns (bqm, info)
  embed_bqm_range_aware   drop-in for dwave.embedding.embed_bqm, so EmulatedQPU.sample can switch with one line

Placement rule: when a coefficient uses fewer couplers (or qubits) than the pair (or chain) has, it goes on the
least loaded ones, heaviest coefficients first. This keeps the load per qubit (|h| + sum |J|) even instead of
stacking pieces on a few qubits.

Run the checks at the bottom with `python r2_builder.py` from this folder, or `python -m range_embedding.r2_builder`.
"""
from __future__ import annotations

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


def place_pieces(problem: LogicalProblem, structure: Structure, rho: float, level: float | None = None) -> Programmed:
    """level=None: every coefficient is shared evenly over all couplers of its pair / all qubits of its chain.
    level=M: a coefficient gets only as many pieces as M demands (the embedding must meet M)."""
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
            pairs = sorted(pairs, key=lambda uv: load[uv[0]] + load[uv[1]])[:count]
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
            qubits = sorted(qubits, key=lambda q: load[q])[:count]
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


def build_target_bqm(structure: Structure, graph: nx.Graph, prog: Programmed, chain_strength: float,
                     offset: float = 0.0, chain_couplers: str = "all"):
    """Spin model on the qubits: placed pieces plus the chain couplers set to -chain_strength.
    Every chain qubit is a variable, also those whose field is zero. As in dwave's embed_bqm, the offset is raised by
    chain_strength per chain coupler, so a state with intact chains has exactly the logical energy."""
    import dimod

    linear = {q: 0.0 for chain in structure.chains for q in chain}
    linear.update(prog.h)

    quadratic = dict(prog.J)
    n_chain_couplers = 0
    for chain in structure.chains:
        for u, v in chain_coupler_list(graph, chain, chain_couplers):
            quadratic[(u, v)] = -float(chain_strength)
            n_chain_couplers += 1
    offset = offset + float(chain_strength) * n_chain_couplers

    return dimod.BinaryQuadraticModel.from_ising(linear, quadratic, offset)


def build(logical_bqm, embedding: dict, target_graph: nx.Graph, ratios: Ratios = Ratios(), *, split: str = "level",
          level: float | None = None, f: float = 1.0, chain_strength: float | None = None,
          chain_couplers: str = "all"):
    """Returns (embedded spin bqm, info dict).
    split="level" : level procedure at `level`; level=None means the embedding's own optimum psi_star
    split="even"  : standard even split over all couplers / qubits (the baseline)
    chain strength: `chain_strength` if given, else f * (largest piece on the common scale)"""
    if split not in ("level", "even"):
        raise ValueError("split must be 'level' or 'even'")

    spin = logical_bqm.change_vartype("SPIN", inplace=False)
    problem = LogicalProblem.from_bqm(spin)
    structure = Embedding.from_dict(embedding).structure(problem, target_graph)

    psi_opt = psi_star(problem, structure, ratios.rho)
    used_level = None if split == "even" else (psi_opt if level is None else level)

    prog = place_pieces(problem, structure, ratios.rho, used_level)
    errors = check_programmed(problem, structure, prog, ratios.rho)
    if errors:
        raise RuntimeError("builder produced an inconsistent model: " + "; ".join(errors[:3]))

    psi = prog.psi(ratios.rho)
    j_f = float(chain_strength) if chain_strength is not None else f * psi
    bqm = build_target_bqm(structure, target_graph, prog, j_f, offset=spin.offset, chain_couplers=chain_couplers)

    loads = prog.qubit_loads()
    max_load = max(loads.values(), default=0.0)
    info = {"split": split, "level": used_level, "psi_star": psi_opt, "psi": psi, "chain_strength": j_f,
            "n_qubits": structure.n_qubits, "n_field_pieces": len(prog.h), "n_coupling_pieces": len(prog.J),
            "max_load": max_load, "max_load_over_chain_strength": max_load / j_f if j_f > 0 else float("nan")}
    return bqm, info


def embed_bqm_range_aware(logical_bqm, embedding: dict, target_adjacency: nx.Graph, chain_strength: float | None = None,
                          *, ratios: Ratios = Ratios(), split: str = "level", level: float | None = None,
                          f: float = 1.0, chain_couplers: str = "all"):
    """Same call shape as dwave.embedding.embed_bqm(bqm, embedding, target_adjacency, chain_strength=...),
    so in EmulatedQPU.sample the line `embedded = embed_bqm(logical_spin, embedding, self.hw.graph, chain_strength=...)`
    can be swapped for this function. Returns only the model; use build() to also get the info dict."""
    bqm, _ = build(logical_bqm, embedding, target_adjacency, ratios, split=split, level=level, f=f,
                   chain_strength=chain_strength, chain_couplers=chain_couplers)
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

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()