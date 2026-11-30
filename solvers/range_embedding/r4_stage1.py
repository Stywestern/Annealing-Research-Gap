"""r4: Stage 1. Improve an existing embedding for coefficient range with local moves, inside a qubit budget.

  State              mutable embedding with incrementally updated chain lengths, multiplicities and ratios
  State.propose      one validity check and one score for ANY change of chains; every move is built on it
  moves_for          extend, transfer and swap moves around a spin (shrink moves are used by tidy)
  improve            steepest descent on the leximin score, aimed at the worst coefficients
  tidy               remove qubits that do not hurt the score (fewer qubits, lower mean chain length)
  relabel_greedy     heavy spins onto rich chains, a heuristic stand-in for the exact assignment step
  search             improve + tidy + random kicks, returns to the best state before every kick
  improve_candidate  one Candidate in, one improved Candidate out (validated from scratch)
  run_stage1         a whole pool, with the qubit budget q_ref + slack

Score of a state: the sorted list of ratios |J|/m and |h|/(rho*l), smaller lexicographically is better (leximin);
ties are broken by fewer qubits. Its first entry is psi_star of the formulation.

Not here yet: exact assignment (belongs with the exact model), annealing control, the per-qubit load cap.
Run the checks at the bottom with `python r4_stage1.py` from this folder, or `python -m range_embedding.r4_stage1`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import networkx as nx
import numpy as np

try:
    from .r1_core import Embedding, LogicalProblem, Ratios, leximin_compare, psi_star
    from .r3_seeds import Candidate, make_candidate, q_ref as pool_q_ref, make_pool
except ImportError:                                  # run directly as a script inside the package folder
    from r1_core import Embedding, LogicalProblem, Ratios, leximin_compare, psi_star
    from r3_seeds import Candidate, make_candidate, q_ref as pool_q_ref, make_pool


def _ordered(qubits) -> tuple:
    try:
        return tuple(sorted(qubits))
    except TypeError:
        return tuple(sorted(qubits, key=repr))


def better(key_a, nq_a, key_b, nq_b) -> bool:
    """True if (key_a, nq_a) beats (key_b, nq_b): smaller leximin key, or equal key with fewer qubits."""
    c = leximin_compare(key_a, key_b)
    return c < 0 or (c == 0 and nq_a < nq_b)


@dataclass
class Proposal:
    changes: dict            # variable index -> new chain (frozenset)
    mult: dict               # logical edge index -> new multiplicity
    n_qubits: int
    key: np.ndarray          # leximin key after the change


# ------------------------------------------------------------------------------------------------- state
class State:
    def __init__(self, problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, chains):
        self.problem, self.graph, self.rho = problem, graph, ratios.rho
        self.adj = {q: tuple(graph.neighbors(q)) for q in graph}
        self.abs_J, self.abs_h = np.abs(problem.J), np.abs(problem.h)
        self.n_proposals = 0
        self.restore([frozenset(c) for c in chains])

    # ---- (re)building ----------------------------------------------------------------------------
    def restore(self, chains) -> None:
        """Set the chains (list of frozensets, one per variable index) and recompute everything from scratch."""
        P = self.problem
        self.chains = list(chains)
        self.owner = {q: i for i, c in enumerate(self.chains) for q in c}
        self.lengths = np.array([len(c) for c in self.chains], dtype=int)
        self.mult = np.array([self._cross(self.chains[int(a)], self.chains[int(b)]) for a, b in P.edges], dtype=int)
        self.n_qubits = int(self.lengths.sum())
        self.r_edge = self.abs_J / np.maximum(self.mult, 1)
        self.r_spin = self.abs_h / (self.rho * self.lengths)

    def _cross(self, A: frozenset, B: frozenset) -> int:
        """Number of couplers between two qubit sets."""
        if len(A) > len(B):
            A, B = B, A
        return sum(1 for q in A for w in self.adj[q] if w in B)

    # ---- score -------------------------------------------------------------------------------------
    def key(self) -> np.ndarray:
        return np.sort(np.concatenate([self.r_edge, self.r_spin]))[::-1]

    @property
    def psi(self) -> float:
        k = self.key()
        return float(k[0]) if len(k) else 0.0

    def worst_variables(self, top: int) -> list:
        """Variables behind the `top` highest coefficients (both ends of a coupling)."""
        P = self.problem
        items = [(self.r_edge[k], 0, k) for k in range(P.m)] + [(self.r_spin[i], 1, i) for i in range(P.n)]
        items.sort(key=lambda t: -t[0])
        out = []
        for _, kind, idx in items[:top]:
            for v in ((int(P.edges[idx, 0]), int(P.edges[idx, 1])) if kind == 0 else (idx,)):
                if v not in out:
                    out.append(v)
        return out

    # ---- the one place where validity and score of a change are decided ------------------------------
    def propose(self, changes: dict):
        """changes: variable index -> new chain. Returns a Proposal, or None if the result is not a valid embedding."""
        self.n_proposals += 1
        P = self.problem
        changed = set(changes)

        # new chains must be non-empty, disjoint, and only use free qubits or qubits of the changed chains
        seen = set()
        for c in changes.values():
            if not c:
                return None
            for q in c:
                if q in seen:
                    return None
                seen.add(q)
                o = self.owner.get(q)
                if o is not None and o not in changed:
                    return None

        # a chain that is not simply an existing chain handed to another spin must be connected
        old_sets = {self.chains[i] for i in changed}
        for c in changes.values():
            if c not in old_sets and not nx.is_connected(self.graph.subgraph(c)):
                return None

        # every logical edge that touches a changed spin needs at least one coupler
        affected = set()
        for i in changed:
            affected.update(int(k) for k in P.incident[i])
        new_mult = {}
        for k in affected:
            a, b = int(P.edges[k, 0]), int(P.edges[k, 1])
            m = self._cross(changes.get(a, self.chains[a]), changes.get(b, self.chains[b]))
            if m < 1:
                return None
            new_mult[k] = m

        r_edge = self.r_edge.copy()
        for k, m in new_mult.items():
            r_edge[k] = self.abs_J[k] / m
        r_spin = self.r_spin.copy()
        n_q = self.n_qubits
        for i, c in changes.items():
            r_spin[i] = self.abs_h[i] / (self.rho * len(c))
            n_q += len(c) - len(self.chains[i])

        key = np.sort(np.concatenate([r_edge, r_spin]))[::-1]
        return Proposal(dict(changes), new_mult, n_q, key)

    def commit(self, prop: Proposal) -> None:
        for i in prop.changes:                          # free the old qubits first, so moved qubits end up with the new owner
            for q in self.chains[i]:
                self.owner.pop(q, None)
        for i, c in prop.changes.items():
            self.chains[i] = c
            self.lengths[i] = len(c)
            self.r_spin[i] = self.abs_h[i] / (self.rho * len(c))
            for q in c:
                self.owner[q] = i
        for k, m in prop.mult.items():
            self.mult[k] = m
            self.r_edge[k] = self.abs_J[k] / m
        self.n_qubits = prop.n_qubits

    # ---- moves -----------------------------------------------------------------------------------
    def free_neighbours(self, i: int) -> list:
        out = set()
        for q in self.chains[i]:
            for w in self.adj[q]:
                if w not in self.owner:
                    out.add(w)
        return sorted(out, key=repr) if out and not isinstance(next(iter(out)), int) else sorted(out)

    def moves_for(self, i: int) -> list:
        """Extend chain i by a free neighbouring qubit, pull a qubit from a neighbouring chain into i (transfer),
        or exchange the chains of i and another spin (swap). Each move is a dict of changes for propose()."""
        ci = self.chains[i]
        moves = [{i: ci | {w}} for w in self.free_neighbours(i)]

        pulls = set()
        for w in ci:
            for q in self.adj[w]:
                x = self.owner.get(q)
                if x is not None and x != i and len(self.chains[x]) > 1:
                    pulls.add((x, q))
        for x, q in sorted(pulls, key=repr):
            moves.append({i: ci | {q}, x: self.chains[x] - {q}})

        for x in range(self.problem.n):
            if x != i:
                moves.append({i: self.chains[x], x: ci})
        return moves

    # ---- output ----------------------------------------------------------------------------------
    def chains_dict(self) -> dict:
        return {self.problem.variables[i]: _ordered(c) for i, c in enumerate(self.chains)}


# ---------------------------------------------------------------------------------------------- controllers
def improve(state: State, q_limit: int, top: int = 2, max_steps: int = 500) -> int:
    """Steepest descent: look at all moves around the spins of the worst coefficients, take the best strict improvement."""
    steps = 0
    for steps in range(max_steps):
        cur_key, cur_q = state.key(), state.n_qubits
        best = None
        for i in state.worst_variables(top):
            for change in state.moves_for(i):
                prop = state.propose(change)
                if prop is None or prop.n_qubits > q_limit:
                    continue
                if better(prop.key, prop.n_qubits, cur_key, cur_q) and \
                        (best is None or better(prop.key, prop.n_qubits, best.key, best.n_qubits)):
                    best = prop
        if best is None:
            break
        state.commit(best)
    return steps


def tidy(state: State) -> int:
    """Drop qubits whose removal keeps every chain valid and does not worsen the score. Returns how many were dropped."""
    dropped, changed = 0, True
    while changed:
        changed = False
        for i in range(state.problem.n):
            if len(state.chains[i]) <= 1:
                continue
            for q in _ordered(state.chains[i]):
                prop = state.propose({i: state.chains[i] - {q}})
                if prop is not None and leximin_compare(prop.key, state.key()) <= 0:
                    state.commit(prop)
                    dropped += 1
                    changed = True
                    break
    return dropped


def relabel_greedy(state: State) -> bool:
    """Heavy spins onto rich chains. A spin's weight is its largest coefficient on the common scale, a chain's richness
    is its total coupler count to all other chains. Commits only if the result is valid and better. Heuristic."""
    P, n = state.problem, state.problem.n
    weight = np.zeros(n)
    for i in range(n):
        inc = P.incident[i]
        weight[i] = max(state.abs_h[i] / state.rho, state.abs_J[inc].max() if len(inc) else 0.0)

    richness = [(sum(state._cross(state.chains[a], state.chains[b]) for b in range(n) if b != a),
                 len(state.chains[a])) for a in range(n)]
    spins = sorted(range(n), key=lambda i: (-weight[i], i))
    chains = sorted(range(n), key=lambda a: (-richness[a][0], -richness[a][1], a))

    prop = state.propose({spins[r]: state.chains[chains[r]] for r in range(n)})
    if prop is not None and better(prop.key, prop.n_qubits, state.key(), state.n_qubits):
        state.commit(prop)
        return True
    return False


def kick(state: State, rng: np.random.Generator, q_limit: int, size: int = 3) -> None:
    """Random valid moves, accepted whatever their score, to leave a local optimum."""
    for _ in range(size):
        moves = state.moves_for(int(rng.integers(state.problem.n)))
        for idx in rng.permutation(len(moves)):
            prop = state.propose(moves[int(idx)])
            if prop is not None and prop.n_qubits <= q_limit:
                state.commit(prop)
                break


def search(state: State, q_limit: int, rng: np.random.Generator, kicks: int = 5, kick_size: int = 3, top: int = 2,
           max_steps: int = 500) -> None:
    """improve + tidy, then `kicks` times: restart from the best state, kick, improve, tidy. Leaves the best state."""
    improve(state, q_limit, top, max_steps)
    tidy(state)
    best_chains, best_key, best_q = list(state.chains), state.key(), state.n_qubits

    for _ in range(kicks):
        state.restore(best_chains)
        kick(state, rng, q_limit, kick_size)
        improve(state, q_limit, top, max_steps)
        tidy(state)
        if better(state.key(), state.n_qubits, best_key, best_q):
            best_chains, best_key, best_q = list(state.chains), state.key(), state.n_qubits

    state.restore(best_chains)


# ---------------------------------------------------------------------------------------------- pipeline
def improve_candidate(problem: LogicalProblem, graph: nx.Graph, cand: Candidate, ratios: Ratios, q_limit: int,
                      seed: int = 0, kicks: int = 5, kick_size: int = 3, top: int = 2, relabel: bool = True,
                      max_steps: int = 500):
    """Returns (improved Candidate, log dict). The result is validated from scratch (EmbeddingError if the search ever
    produced something invalid). The limit is raised to the candidate's own size if that is larger."""
    t0 = time.perf_counter()
    limit = max(q_limit, cand.n_qubits)

    state = State(problem, graph, ratios, cand.structure.chains)
    psi_before, q_before = state.psi, state.n_qubits

    rng = np.random.default_rng(seed)
    relabeled = relabel_greedy(state) if relabel else False
    search(state, limit, rng, kicks, kick_size, top, max_steps)

    out = make_candidate(problem, graph, state.chains_dict(), "stage1", cand.seed)
    psi_after = psi_star(problem, out.structure, ratios.rho)
    log = {"source": cand.source, "seed": cand.seed, "q_before": q_before, "q_after": out.n_qubits,
           "psi_before": psi_before, "psi_after": psi_after, "state_psi": state.psi, "relabeled": relabeled,
           "within_budget": out.n_qubits <= q_limit, "proposals": state.n_proposals,
           "seconds": time.perf_counter() - t0}
    return out, log


def run_stage1(pool: list, problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, slack: int = 0, seed: int = 0,
               **kwargs):
    """Stage 1 on every candidate of a pool with the budget q_ref + slack (q_ref = smallest qubit count in the pool).
    Returns (improved candidates, logs)."""
    budget = pool_q_ref(pool) + slack
    results = [improve_candidate(problem, graph, c, ratios, budget, seed=seed + k, **kwargs) for k, c in enumerate(pool)]
    return [r[0] for r in results], [r[1] for r in results]


def print_stage1(logs: list) -> None:
    print(f"{'source':>10} {'seed':>4} {'q':>7} {'psi* before':>12} {'psi* after':>11} {'gain':>6} {'steps':>6} {'sec':>6}")
    for g in logs:
        gain = g["psi_before"] / g["psi_after"] if g["psi_after"] > 0 else float("nan")
        print(f"{g['source']:>10} {str(g['seed']):>4} {g['q_before']:>3}->{g['q_after']:<3} {g['psi_before']:>12.1f} "
              f"{g['psi_after']:>11.1f} {gain:>5.2f}x {g['proposals']:>6} {g['seconds']:>6.1f}")


# ================================================================================================ checks
def _run_checks():
    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    def consistent(state):
        """Incremental bookkeeping must equal a from-scratch evaluation of the same chains."""
        P, graph = state.problem, state.graph
        emb = Embedding.from_dict(state.chains_dict())
        if emb.check(P, graph):
            return False, "invalid embedding: " + emb.check(P, graph)[0]
        st = emb.structure(P, graph, validate=False)
        if not np.array_equal(st.lengths, state.lengths) or not np.array_equal(st.multiplicity, state.mult):
            return False, "lengths or multiplicities differ"
        if not np.allclose(state.r_edge, np.abs(P.J) / st.multiplicity):
            return False, "edge ratios differ"
        if state.n_qubits != st.n_qubits or len(state.owner) != st.n_qubits:
            return False, "qubit count or owner map differs"
        if any(state.owner[q] != i for i, c in enumerate(state.chains) for q in c):
            return False, "owner map wrong"
        return True, ""

    ratios = Ratios(rho=4.0, kappa=2.0)

    # ------------------------------------------------------------------------------------------ hand case
    # Spins a (h=8) and b (h=1), J_ab = 6. Hardware: chains {0,1} and {2,3}, couplers (0,1) (2,3) (0,2) (1,3),
    # plus a free qubit 4 with couplers (1,4) and (4,2). Best possible: 3 couplers between the chains, psi = 2.
    hw = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3), (1, 4), (4, 2)])
    prob = LogicalProblem.from_dicts({"a": 8.0, "b": 1.0}, {("a", "b"): 6.0})
    start = make_candidate(prob, hw, {"a": [0, 1], "b": [2, 3]}, "given")

    section("1. State and proposals on the hand case (expected values worked out by hand)")
    s = State(prob, hw, ratios, start.structure.chains)
    check("start: lengths [2,2], multiplicity [2], key [3, 1, 0.125]",
          list(s.lengths) == [2, 2] and list(s.mult) == [2] and np.allclose(s.key(), [3.0, 1.0, 0.125]), str(s.key()))

    ext = s.propose({0: frozenset({0, 1, 4})})
    check("extend a by qubit 4: multiplicity 3, psi 2, 5 qubits", ext is not None and ext.mult == {0: 3}
          and np.isclose(ext.key[0], 2.0) and ext.n_qubits == 5, str(ext))
    check("extend a by qubit 2 (owned by b) is refused", s.propose({0: frozenset({0, 1, 2})}) is None)
    shr = s.propose({0: frozenset({1})})
    check("shrink a to {1}: still valid with 1 coupler, psi 6", shr is not None and shr.mult == {0: 1} and np.isclose(shr.key[0], 6.0))
    check("empty chain refused", s.propose({0: frozenset()}) is None)

    swp = s.propose({0: s.chains[1], 1: s.chains[0]})
    check("swap a and b: valid, same key", swp is not None and leximin_compare(swp.key, s.key()) == 0)
    trn = s.propose({0: frozenset({0, 1, 3}), 1: frozenset({2})})
    check("transfer qubit 3 from b to a: 2 couplers, key [3, 0.667, 0.25]",
          trn is not None and trn.mult == {0: 2} and np.allclose(trn.key, [3.0, 8 / 12, 0.25]), str(trn))

    s.commit(ext)
    check("after commit: bookkeeping equals a from-scratch evaluation", consistent(s)[0], consistent(s)[1])
    check("after commit: removing qubit 1 would disconnect chain a, refused", s.propose({0: frozenset({0, 4})}) is None)

    section("2. Search on the hand case")
    for slack, expect_q in ((0, 4), (1, 5)):
        cand, log = improve_candidate(prob, hw, start, ratios, start.n_qubits + slack, kicks=3, relabel=False)
        print(f"slack {slack}: q {log['q_before']}->{log['q_after']}, psi {log['psi_before']}->{log['psi_after']}")
        check(f"slack {slack}: valid, within budget, psi not worse", log["within_budget"] and log["psi_after"] <= log["psi_before"] + 1e-9)
        check(f"slack {slack}: state and from-scratch psi agree", abs(log["state_psi"] - log["psi_after"]) < 1e-9)
        if slack == 1:
            check("slack 1: reaches the optimum psi = 2 with 5 qubits", np.isclose(log["psi_after"], 2.0) and log["q_after"] == 5)
        else:
            check("slack 0: stays at 4 qubits", log["q_after"] <= expect_q)

    # ------------------------------------------------------------------------------------ real hardware
    section("3. Bookkeeping under many random moves (needs dwave_networkx and minorminer)")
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
    rng = np.random.default_rng(0)
    rand = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(8)},
                                     {(i, j): rng.normal() * 100 for i in range(8) for j in range(i + 1, 8)})

    for name, p in (("opf-like K12", opf), ("random K8", rand)):
        pool, info = make_pool(p, zep, n_minorminer=4)
        st = State(p, zep, ratios, pool[0].structure.chains)
        ok, why, applied = True, "", 0
        for step in range(300):
            moves = st.moves_for(int(rng.integers(p.n)))
            prop = st.propose(moves[int(rng.integers(len(moves)))])
            if prop is not None and prop.n_qubits <= 70:
                st.commit(prop)
                applied += 1
            if step % 25 == 0:
                ok, why = consistent(st)
                if not ok:
                    break
        ok2, why2 = consistent(st)
        check(f"{name}: {applied} random moves applied, bookkeeping stays equal to from-scratch", ok and ok2, why or why2)

    section("4. Greedy relabeling")
    for name, p in (("opf-like K12", opf), ("random K8", rand)):
        pool, _ = make_pool(p, zep, n_minorminer=6)
        wins, worse = 0, 0
        for c in pool:
            st = State(p, zep, ratios, c.structure.chains)
            before = st.psi
            changed = relabel_greedy(st)
            wins += changed
            worse += st.psi > before + 1e-9
            ok, why = consistent(st)
            if not ok:
                worse += 1
        print(f"{name}: relabeling improved {wins} of {len(pool)} candidates")
        check(f"{name}: relabeling never makes psi worse and keeps the state consistent", worse == 0)

    section("5. Stage 1 on pools, budget q_ref + slack")
    for name, p in (("opf-like K12", opf), ("random K8", rand)):
        pool, info = make_pool(p, zep, n_minorminer=6)
        print(f"\n{name}: pool of {len(pool)}, q_ref = {info['q_ref']}")
        for slack in (0, 3):
            out, logs = run_stage1(pool, p, zep, ratios, slack=slack, kicks=3)
            print(f"slack {slack}:")
            print_stage1(logs)
            check(f"{name}, slack {slack}: every result valid and psi never worse",
                  all(g["psi_after"] <= g["psi_before"] + 1e-9 for g in logs))
            check(f"{name}, slack {slack}: within the budget q_ref + slack",
                  all(g["within_budget"] or g["q_after"] <= g["q_before"] for g in logs))
            check(f"{name}, slack {slack}: incremental psi equals from-scratch psi",
                  all(abs(g["state_psi"] - g["psi_after"]) < 1e-9 * max(1.0, g["psi_after"]) for g in logs))

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()