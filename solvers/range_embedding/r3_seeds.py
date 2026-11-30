"""r3: seeds. Starting embeddings for the search stages, and the reference qubit count.

  Candidate       an embedding together with its Structure and where it came from
  from_given      validate an embedding you already have (for example the 23-qubit one of the report)
  from_minorminer many seeds of the standard heuristic embedder
  from_clique     clique templates (dense problems), optionally with shuffled spin-to-chain assignments
  dedupe          drop duplicates, either identical embeddings or embeddings with the same pool of chains
  q_ref           smallest qubit count in the pool (the reference for the qubit budget q_ref + s)
  pool_table      one row of static metrics per candidate (baselines 1 and 2 of the evaluation plan)
  make_pool       all of the above in one call

Seeds are starting points only: the search stages are free to leave them.
Run the checks at the bottom with `python r3_seeds.py` from this folder, or `python -m range_embedding.r3_seeds`.
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

try:
    from .r1_core import Embedding, EmbeddingError, LogicalProblem, Ratios, Structure, evaluate, psi_star
except ImportError:                                  # run directly as a script inside the package folder
    from r1_core import Embedding, EmbeddingError, LogicalProblem, Ratios, Structure, evaluate, psi_star


# ------------------------------------------------------------------------------------------------ candidate
@dataclass(frozen=True, eq=False)
class Candidate:
    embedding: Embedding
    structure: Structure
    source: str                  # "given", "minorminer", "clique"
    seed: int | None = None

    @property
    def n_qubits(self) -> int:
        return self.structure.n_qubits

    def chain_key(self) -> tuple:
        """Identity of the full embedding: which qubit set belongs to which variable."""
        return tuple(frozenset(c) for c in self.structure.chains)

    def pool_key(self) -> frozenset:
        """Identity of the pool of chains, ignoring which variable sits on which chain."""
        return frozenset(frozenset(c) for c in self.structure.chains)


def make_candidate(problem: LogicalProblem, graph: nx.Graph, chains: dict, source: str,
                   seed: int | None = None) -> Candidate:
    """Validates (raises EmbeddingError if invalid) and wraps the embedding."""
    emb = Embedding.from_dict(chains)
    return Candidate(emb, emb.structure(problem, graph), source, seed)


# ----------------------------------------------------------------------------------------------- sources
def from_given(problem: LogicalProblem, graph: nx.Graph, chains: dict, source: str = "given") -> Candidate:
    return make_candidate(problem, graph, chains, source)


def from_minorminer(problem: LogicalProblem, graph: nx.Graph, seeds, **kwargs):
    """One embedding per seed from minorminer.find_embedding (extra keyword arguments, for example timeout, are passed on).
    Returns (candidates, failed_seeds). A seed fails when the embedder returns nothing."""
    import minorminer

    source_graph = problem.graph()
    found, failed = [], []
    for seed in seeds:
        raw = minorminer.find_embedding(source_graph, graph, random_seed=int(seed), **kwargs)
        if not raw:
            failed.append(seed)
            continue
        chains = {problem.variables[v]: tuple(c) for v, c in raw.items()}
        found.append(make_candidate(problem, graph, chains, "minorminer", int(seed)))
    return found, failed


def from_clique(problem: LogicalProblem, graph: nx.Graph, n_variants: int = 1, seed: int = 0):
    """Clique embedding of K_n (n = number of spins) from minorminer.busclique, valid for any logical graph on n spins.
    The first variant assigns spins to chains in index order, further variants use seeded random assignments.
    Returns (candidates, note); the note says why the list is empty if it is."""
    try:
        from minorminer import busclique
        clique = busclique.find_clique_embedding(problem.n, graph)
    except Exception as exc:                          # busclique needs a D-Wave style graph and may not find a clique
        return [], f"clique template unavailable: {type(exc).__name__}: {exc}"
    if not clique or len(clique) < problem.n:
        return [], "no clique template of this size on this graph"

    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_variants):
        order = np.arange(problem.n) if k == 0 else rng.permutation(problem.n)
        chains = {problem.variables[i]: tuple(clique[int(order[i])]) for i in range(problem.n)}
        out.append(make_candidate(problem, graph, chains, "clique", k))
    return out, ""


# ---------------------------------------------------------------------------------------------- pool tools
def dedupe(candidates: list, by: str = "chains") -> list:
    """by="chains": drop identical embeddings. by="pool": also drop embeddings that only differ by relabeling
    (same set of chains), which is what the relabeling step of the search would find anyway. First one is kept."""
    if by not in ("chains", "pool"):
        raise ValueError("by must be 'chains' or 'pool'")
    seen, out = set(), []
    for c in candidates:
        key = c.chain_key() if by == "chains" else c.pool_key()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def q_ref(candidates: list) -> int:
    """Smallest qubit count among the candidates: the reference for the budget q_ref + s."""
    if not candidates:
        raise ValueError("no candidates")
    return min(c.n_qubits for c in candidates)


def pool_table(candidates: list, problem: LogicalProblem, ratios: Ratios, level: float | None = None,
               f: float = 1.0) -> list:
    """One dict per candidate with the static metrics of r1.evaluate, sorted by psi_star (then by qubit count).
    Columns ending in _even are baseline 1 (standard even split), _capped is baseline 2 (level procedure)."""
    rows = []
    for c in candidates:
        row = evaluate(problem, c.structure, ratios, level, f)
        row.update({"source": c.source, "seed": c.seed})
        rows.append(row)
    return sorted(rows, key=lambda r: (r["psi_star"], r["n_qubits"]))


def print_table(rows: list, limit: int | None = None) -> None:
    print(f"{'source':>10} {'seed':>4} {'q':>3} {'mean L':>6} {'max L':>5} {'psi*':>10} {'D_norm even':>11} {'D_norm cap':>10}")
    for r in rows[:limit]:
        print(f"{r['source']:>10} {str(r['seed']):>4} {r['n_qubits']:>3} {r['mean_chain_length']:>6.2f} "
              f"{r['max_chain_length']:>5} {r['psi_star']:>10.1f} {r['D_norm_even']:>11.1f} {r['D_norm_capped']:>10.1f}")


def make_pool(problem: LogicalProblem, graph: nx.Graph, n_minorminer: int = 10, clique_variants: int = 0,
              given: tuple = (), dedupe_by: str = "chains", **minorminer_kwargs):
    """Seeds from the standard embedder, optional clique templates and optional given embeddings (dicts).
    Returns (pool, info) where info has q_ref and the counts, so the qubit budget is known from the start."""
    pool = [make_candidate(problem, graph, g, "given") for g in given]

    found, failed = from_minorminer(problem, graph, range(n_minorminer), **minorminer_kwargs)
    pool += found

    note = ""
    if clique_variants > 0:
        cliques, note = from_clique(problem, graph, clique_variants)
        pool += cliques

    before = len(pool)
    pool = dedupe(pool, dedupe_by)
    info = {"q_ref": q_ref(pool) if pool else None, "n_candidates": len(pool), "n_removed_as_duplicates": before - len(pool),
            "failed_seeds": failed, "clique_note": note}
    return pool, info


# ================================================================================================ checks
def _run_checks():
    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    ratios = Ratios(rho=4.0, kappa=2.0)

    # ------------------------------------------------------------------------------------------ hand case
    hw = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3)])
    prob = LogicalProblem.from_dicts({"a": 8.0, "b": 1.0}, {("a", "b"): 6.0})

    section("1. Given embeddings and duplicates (hand case)")
    ca = from_given(prob, hw, {"a": [0, 1], "b": [2, 3]})
    cb = from_given(prob, hw, {"a": [2, 3], "b": [0, 1]})
    cc = from_given(prob, hw, {"a": [0, 1], "b": [2, 3]})
    check("valid embedding accepted, source is 'given'", ca.source == "given" and ca.n_qubits == 4)
    try:
        from_given(prob, hw, {"a": [0, 3], "b": [2]})
        check("invalid embedding raises EmbeddingError", False)
    except EmbeddingError:
        check("invalid embedding raises EmbeddingError", True)
    check("chain_key tells a and b apart, pool_key does not", ca.chain_key() != cb.chain_key() and ca.pool_key() == cb.pool_key())
    check("dedupe by chains: identical copy removed, relabeled kept", len(dedupe([ca, cb, cc], "chains")) == 2)
    check("dedupe by pool: relabeled copy removed too", len(dedupe([ca, cb, cc], "pool")) == 1)
    check("dedupe keeps the first candidate", dedupe([cb, ca], "pool")[0] is cb)
    check("q_ref is the smallest qubit count", q_ref([ca, cb]) == 4)
    rows = pool_table([ca, cb], prob, ratios)
    check("pool_table gives one row per candidate with psi_star = 3", len(rows) == 2 and all(abs(r["psi_star"] - 3.0) < 1e-12 for r in rows))

    # ------------------------------------------------------------------------------------ real hardware
    section("2. minorminer seeds on Zephyr (needs dwave_networkx and minorminer)")
    try:
        import dwave_networkx as dnx
        import minorminer  # noqa: F401
    except ImportError as exc:
        print(f"skipped: {exc}")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return

    zep = dnx.zephyr_graph(2, 3)
    k = np.array([1, 2, 4, 8, 1, 2, 4, 3, 1, 2, 4, 8])
    opf = LogicalProblem.from_dicts({i: 675.0 * k[i] for i in range(12)},
                                    {(i, j): 225.0 * k[i] * k[j] for i in range(12) for j in range(i + 1, 12)})

    pool, info = make_pool(opf, zep, n_minorminer=10, clique_variants=3)
    print(f"opf-like K12: {info}")
    check("pool is not empty and every candidate is valid", len(pool) > 0 and all(c.embedding.check(opf, zep) == [] for c in pool))
    check("q_ref equals the smallest qubit count in the pool", info["q_ref"] == min(c.n_qubits for c in pool))
    check("all pool entries are distinct embeddings", len(dedupe(pool, "chains")) == len(pool))
    print_table(pool_table(pool, opf, ratios), limit=8)

    again, _ = from_minorminer(opf, zep, [0, 1])
    first, _ = from_minorminer(opf, zep, [0, 1])
    check("same seeds give the same embeddings (reproducible)",
          [c.chain_key() for c in again] == [c.chain_key() for c in first])

    section("3. Clique templates")
    cliques, note = from_clique(opf, zep, n_variants=3, seed=0)
    if cliques:
        lengths = sorted({int(x) for c in cliques for x in c.structure.lengths})
        check("clique candidates are valid and cover all spins", all(c.embedding.check(opf, zep) == [] for c in cliques))
        check("variants differ by assignment but share the same pool of chains",
              len({c.pool_key() for c in cliques}) == 1 and (len(cliques) == 1 or len({c.chain_key() for c in cliques}) > 1))
        print(f"clique chain lengths: {lengths}, qubits: {cliques[0].n_qubits}")
    else:
        print(f"skipped: {note}")

    section("4. A sparse problem (random 3-regular graph on 20 spins), and a failing case")
    rng = np.random.default_rng(1)
    reg = nx.random_regular_graph(3, 20, seed=1)
    sparse = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(20)},
                                       {(a, b): rng.normal() * 100 for a, b in reg.edges})
    spool, sinfo = make_pool(sparse, zep, n_minorminer=6)
    print(f"sparse: {sinfo}")
    check("sparse problem: valid candidates found", len(spool) > 0 and all(c.embedding.check(sparse, zep) == [] for c in spool))
    print_table(pool_table(spool, sparse, ratios), limit=6)

    tiny = nx.Graph([(0, 1), (1, 2)])
    got, failed = from_minorminer(opf, tiny, [0, 1], timeout=1)
    check("impossible problem: no candidates, all seeds reported as failed", got == [] and failed == [0, 1])

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()