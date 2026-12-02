"""r5c: the exact engine for small problems, and a cheap lower bound for any problem.

WHAT IT IS FOR
  Every heuristic in r5a and r4 ends at some psi_star. How far from the best possible is that? For small instances this
  file finds the TRUE optimum (the smallest psi_star over all embeddings within a qubit budget), so heuristics can be
  scored against it; for large instances it gives a lower bound that is cheap but loose.

THE EXACT MODEL (one feasibility problem per level)
  psi_star of an embedding is the largest of |J|/m over all logical edges and |h|/(rho*l) over all spins, where m is the
  number of couplers between two chains and l the length of a chain. Fix a level M. "psi_star <= M" holds exactly when every
  logical edge has at least d = ceil(|J|/M) couplers and every chain has at least t = ceil(|h|/(rho*M)) qubits (r1.demands).
  That is a LINEAR feasibility problem in 0/1 variables, which a MILP solver (HiGHS, through scipy.optimize.milp) can decide:
    x[i,v]      spin i uses qubit v (each qubit at most one spin, at most `budget` qubits in total)
    c[k,e,o]    logical edge k has a coupler on hardware edge e in orientation o (only allowed if both ends belong to the
                right chains; the solver then needs at least d_k of them)
    root, g, f  a flow formulation of "every chain is connected": one root per chain, one unit of flow sent from the root to every
                other qubit of the chain, flow allowed only on couplers inside the chain
  Feasibility is monotone in M (a larger level is easier), so the optimum is found by BISECTION over the level ladder (r1).
  The answer is exact over the ladder, i.e. for levels at or above the floor of r1.level_ladder; the optimum itself lies on it.
  Every embedding the solver returns is re-validated with r1 and its psi_star recomputed from scratch.

HONEST LIMITS
  The model has about n*(|V| + 2|E|) + 2*m*|E| variables (n spins, m logical edges, |V| qubits, |E| couplers) and no symmetry
  breaking. It is meant for small hardware pieces and a handful of spins. On bigger cases a level may end as 'unknown' when the
  time limit is hit; the result then carries an upper bound (the best embedding found) and a lower bound, and says so.

THE CHEAP LOWER BOUND
  Counting only, no geometry: a connected chain of l qubits has at most (Delta-2)*l + 2 couplers leaving it (r1's
  min_chain_length_bound), the chains need sum(l) <= budget qubits, and couplers plus chain-internal couplers cannot exceed
  min(|E|, budget*Delta/2). The smallest level that passes is a lower bound on psi_star. It is valid but loose on structured chips.

ALSO HERE
  brute_force   exhaustive search over all assignments of qubits to spins, for tiny hardware only; used to check the model.

Run the checks at the bottom: `python r5c_exact.py` from this folder (needs scipy >= 1.9). Section 4 also needs dwave_networkx
and minorminer; `quick` shortens the time limits, `try-large` also attempts the K8 case on the full Zephyr(2,3) block.
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

try:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

try:
    from .r1_core import EmbeddingError, LogicalProblem, Ratios, demands, level_ladder, min_chain_length_bound, psi_star
    from .r3_seeds import Candidate, make_candidate
except ImportError:
    from r1_core import EmbeddingError, LogicalProblem, Ratios, demands, level_ladder, min_chain_length_bound, psi_star
    from r3_seeds import Candidate, make_candidate

TOL = 1e-9


# ==================================================================================================== cheap bound
def _hardware_stats(graph: nx.Graph) -> tuple:
    return max((d for _, d in graph.degree), default=0), graph.number_of_edges()


def counting_feasible(problem: LogicalProblem, graph: nx.Graph, level: float, rho: float, q_budget: int) -> bool:
    """Necessary condition for 'some embedding within the budget has psi_star <= level' (counting only)."""
    if problem.n > q_budget:
        return False
    delta, n_edges = _hardware_stats(graph)
    d, t = demands(problem, level, rho)
    lmin = min_chain_length_bound(problem, d, t, max(delta, 3))      # a larger delta only weakens the bound, so it stays valid
    if lmin.sum() > q_budget:
        return False
    capacity = min(n_edges, (q_budget * delta) // 2)                 # couplers among the used qubits
    return d.sum() + (lmin.sum() - problem.n) <= capacity


def counting_lower_bound(problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, q_budget: int) -> dict:
    """Lower bound on psi_star over the level ladder. Returns {'psi_lb', 'index', 'ladder'}: levels with an index above `index`
    are impossible. psi_lb = inf if even the top level fails (no embedding can exist within the budget)."""
    lad = level_ladder(problem, ratios.rho)
    if len(lad) == 0:
        return {"psi_lb": 0.0, "index": -1, "ladder": lad}
    last = -1
    for i, lev in enumerate(lad):                       # descending levels; feasibility is monotone, so stop at the first failure
        if not counting_feasible(problem, graph, float(lev), ratios.rho, q_budget):
            break
        last = i
    return {"psi_lb": float(lad[last]) if last >= 0 else float("inf"), "index": last, "ladder": lad}


# =================================================================================================== brute force
@dataclass
class BruteResult:
    psi: float
    chains: dict
    n_qubits: int


def brute_force(problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, q_budget: int, max_states: int = 3_000_000):
    """Optimal psi_star (ties: fewer qubits) by trying every assignment of every qubit to 'unused' or to a spin.
    Only for tiny hardware: (n+1)^|V| states, refused above max_states. None if no valid embedding fits the budget."""
    nodes = list(graph.nodes)
    nV, n = len(nodes), problem.n
    if (n + 1) ** nV > max_states:
        raise ValueError(f"{(n + 1) ** nV} states: too many for brute force")
    pos = {v: i for i, v in enumerate(nodes)}
    adj = [[pos[w] for w in graph.neighbors(v)] for v in nodes]
    edges = [(int(a), int(b)) for a, b in problem.edges]
    absJ, absh, rho = np.abs(problem.J), np.abs(problem.h), ratios.rho

    best = None
    for assign in itertools.product(range(n + 1), repeat=nV):
        used = nV - assign.count(0)
        if used > q_budget or used < n:
            continue
        chains = [[v for v in range(nV) if assign[v] == s + 1] for s in range(n)]
        if any(not c for c in chains):
            continue

        connected = True
        for c in chains:
            seen, stack, members = {c[0]}, [c[0]], set(c)
            while stack:
                u = stack.pop()
                for w in adj[u]:
                    if w in members and w not in seen:
                        seen.add(w)
                        stack.append(w)
            if len(seen) != len(c):
                connected = False
                break
        if not connected:
            continue

        psi, ok = 0.0, True
        for k, (a, b) in enumerate(edges):
            m = sum(1 for u in chains[a] for w in adj[u] if assign[w] == b + 1)
            if m == 0:
                ok = False
                break
            psi = max(psi, absJ[k] / m)
        if not ok:
            continue
        for s in range(n):
            psi = max(psi, absh[s] / (rho * len(chains[s])))

        if best is None or psi < best[0] * (1 - 1e-12) or (abs(psi - best[0]) <= 1e-12 * max(best[0], 1.0) and used < best[2]):
            best = (psi, chains, used)

    if best is None:
        return None
    return BruteResult(best[0], {problem.variables[s]: tuple(nodes[v] for v in best[1][s]) for s in range(n)}, best[2])


# ================================================================================================== the MILP model
class _Rows:
    """Sparse constraint rows: lo <= sum(coef * var) <= hi."""

    def __init__(self):
        self.r, self.c, self.v, self.lo, self.hi = [], [], [], [], []

    def add(self, terms, lo: float, hi: float) -> None:
        row = len(self.lo)
        for col, val in terms:
            self.r.append(row)
            self.c.append(col)
            self.v.append(val)
        self.lo.append(lo)
        self.hi.append(hi)

    def matrix(self, n_vars: int):
        return coo_matrix((self.v, (self.r, self.c)), shape=(len(self.lo), n_vars)).tocsr()


def solve_level(problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, level: float, q_budget: int,
                time_limit: float = 30.0, minimize_qubits: bool = False):
    """Is there an embedding within the budget with psi_star <= level? Returns (status, Candidate or None) with status
    'feasible', 'infeasible' (proven) or 'unknown' (time limit without an answer)."""
    if not HAVE_SCIPY:
        raise ImportError("scipy >= 1.9 is needed for the exact model")
    n, m = problem.n, problem.m
    d, t = demands(problem, level, ratios.rho)
    if n > q_budget or int(t.sum()) > q_budget:
        return "infeasible", None

    nodes = list(graph.nodes)
    nV = len(nodes)
    pos = {v: i for i, v in enumerate(nodes)}
    hw_edges = [(pos[u], pos[v]) for u, v in graph.edges]
    nE = len(hw_edges)
    nA = 2 * nE                                                     # arcs: 2e is u -> v, 2e + 1 is v -> u
    into = [[] for _ in range(nV)]
    out_of = [[] for _ in range(nV)]
    for e, (u, v) in enumerate(hw_edges):
        out_of[u].append(2 * e)
        into[v].append(2 * e)
        out_of[v].append(2 * e + 1)
        into[u].append(2 * e + 1)
    # longest possible chain i: the budget minus what every other chain needs at least (a tight big-M helps the relaxation)
    l_cap = [max(1, q_budget - (int(t.sum()) - int(t[i]))) for i in range(n)]
    l_max = max(l_cap)

    X0, R0, G0, F0 = 0, n * nV, 2 * n * nV, 3 * n * nV
    C0 = F0 + n * nA
    n_vars = C0 + m * nE * 2

    def X(i, v): return X0 + i * nV + v
    def R(i, v): return R0 + i * nV + v
    def G(i, v): return G0 + i * nV + v
    def F(i, a): return F0 + i * nA + a
    def C(k, e, o): return C0 + (k * nE + e) * 2 + o

    rows = _Rows()
    for v in range(nV):                                             # a qubit belongs to at most one chain
        rows.add([(X(i, v), 1.0) for i in range(n)], 0.0, 1.0)
    rows.add([(X(i, v), 1.0) for i in range(n) for v in range(nV)], 0.0, float(q_budget))        # qubit budget
    for i in range(n):
        rows.add([(X(i, v), 1.0) for v in range(nV)], float(t[i]), float(l_cap[i]))                # chain length demand
        rows.add([(R(i, v), 1.0) for v in range(nV)], 1.0, 1.0)                                    # exactly one root
        for v in range(nV):
            rows.add([(R(i, v), 1.0), (X(i, v), -1.0)], -np.inf, 0.0)                              # the root is in the chain
            rows.add([(G(i, v), 1.0), (R(i, v), -float(l_cap[i]))], -np.inf, 0.0)                  # supply only at the root
            # flow balance: inflow - outflow - x + g = 0 (the root keeps one unit and sends l - 1; every other chain qubit eats one)
            rows.add([(F(i, a), 1.0) for a in into[v]] + [(F(i, a), -1.0) for a in out_of[v]] + [(X(i, v), -1.0), (G(i, v), 1.0)], 0.0, 0.0)
        if nV <= 150:                                               # symmetry breaking: the root is the lowest-numbered qubit of the chain
            for v in range(nV):
                for u in range(v):
                    rows.add([(R(i, v), 1.0), (X(i, u), 1.0)], -np.inf, 1.0)
        # valid inequality: the couplers leaving the chain must cover its demands, and a connected chain of l qubits uses
        # at least l - 1 inner couplers, each counted twice in the degree sum, so sum (deg - 2) x >= (sum of demands) - 2
        need = sum(int(d[k]) for k in range(m) if i in (int(problem.edges[k, 0]), int(problem.edges[k, 1])))
        rows.add([(X(i, v), float(graph.degree(nodes[v]) - 2)) for v in range(nV)], float(need - 2), np.inf)
        for e, (u, v) in enumerate(hw_edges):
            for a, (tail, head) in ((2 * e, (u, v)), (2 * e + 1, (v, u))):                         # flow only along couplers inside the chain
                rows.add([(F(i, a), 1.0), (X(i, tail), -float(l_cap[i] - 1))], -np.inf, 0.0)
                rows.add([(F(i, a), 1.0), (X(i, head), -float(l_cap[i] - 1))], -np.inf, 0.0)
    for k in range(m):                                              # coupler demands
        a_, b_ = int(problem.edges[k, 0]), int(problem.edges[k, 1])
        for e, (u, v) in enumerate(hw_edges):
            for o, (ua, vb) in enumerate(((u, v), (v, u))):          # orientation: spin a on ua, spin b on vb
                rows.add([(C(k, e, o), 1.0), (X(a_, ua), -1.0)], -np.inf, 0.0)
                rows.add([(C(k, e, o), 1.0), (X(b_, vb), -1.0)], -np.inf, 0.0)
        rows.add([(C(k, e, o), 1.0) for e in range(nE) for o in range(2)], float(d[k]), np.inf)
    for e in range(nE):                                             # a hardware coupler carries at most one logical coupling
        rows.add([(C(k, e, o), 1.0) for k in range(m) for o in range(2)], -np.inf, 1.0)

    lo_b, hi_b = np.zeros(n_vars), np.ones(n_vars)
    hi_b[G0:C0] = float(l_max)                                      # g and f are continuous in [0, l_max]
    integ = np.zeros(n_vars)
    integ[X0:G0] = 1                                                # x and root are binary
    cost = np.zeros(n_vars)
    if minimize_qubits:
        cost[X0:R0] = 1.0

    res = milp(c=cost, constraints=LinearConstraint(rows.matrix(n_vars), np.array(rows.lo), np.array(rows.hi)),
               integrality=integ, bounds=Bounds(lo_b, hi_b), options={"time_limit": float(max(time_limit, 0.5)), "disp": False})

    if res.status == 2:
        return "infeasible", None
    if res.x is None or res.status not in (0, 1):
        return "unknown", None

    x = res.x[X0:R0].reshape(n, nV) > 0.5
    chains = {problem.variables[i]: tuple(nodes[v] for v in range(nV) if x[i, v]) for i in range(n)}
    try:
        cand = make_candidate(problem, graph, chains, "exact")
    except EmbeddingError:                                          # the model must never hand back an invalid embedding
        return "error", None
    if psi_star(problem, cand.structure, ratios.rho) > level * (1 + TOL) or cand.n_qubits > q_budget:
        return "error", None
    return "feasible", cand


# ============================================================================================== the exact driver
@dataclass
class ExactResult:
    candidate: Candidate | None
    psi_best: float                      # psi_star of the best embedding found (inf if none)
    psi_lower: float                     # proven lower bound on the optimum (over the ladder)
    proven: bool                         # True: psi_best is the optimum
    status: str                          # 'optimal', 'bounded', 'infeasible', 'unknown'
    seconds: float = 0.0
    probes: list = field(default_factory=list)       # one dict per MILP call: level, status, seconds


def solve_exact(problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, q_budget: int, time_limit: float = 120.0,
                incumbent: Candidate | None = None, polish: bool = True, strategy: str = "bisect") -> ExactResult:
    """Smallest psi_star over all embeddings within q_budget, by bisection over the level ladder. `incumbent` (any valid
    embedding within the budget) only gives the search a starting point; it does not change the answer. strategy 'bisect'
    halves the ladder interval each time; 'descend' only asks the next better level than the best one known, spending the
    whole time on the one question that matters ("can the incumbent be improved at all?")."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    rho = ratios.rho
    lad = level_ladder(problem, rho)
    probes: list = []

    def lower_from(proven_inf_idx: int) -> float:
        """Every level with index >= proven_inf_idx is infeasible, so the optimum is at least the next level up the ladder."""
        if proven_inf_idx >= len(lad):
            return float(lad[-1])                       # nothing proven infeasible: only the floor of the ladder
        return float(lad[proven_inf_idx - 1]) if proven_inf_idx > 0 else float("inf")

    def finish(cand, lower, proven, status):
        psi = psi_star(problem, cand.structure, rho) if cand is not None else float("inf")
        return ExactResult(cand, psi, lower, proven, status, time.perf_counter() - t0, probes)

    if len(lad) == 0:                                              # nothing to divide
        return finish(None, 0.0, False, "unknown")
    ct = counting_lower_bound(problem, graph, ratios, q_budget)
    if ct["index"] < 0:
        return finish(None, float("inf"), True, "infeasible")

    best, lo = None, -1                                            # lo: deepest ladder index known to be feasible
    if incumbent is not None and incumbent.n_qubits <= q_budget:
        best = incumbent
        psi_inc = psi_star(problem, incumbent.structure, rho)
        lo = int(np.sum(lad >= psi_inc * (1 - TOL))) - 1
    hi = ct["index"] + 1                                           # first index not (yet) feasible
    proven_inf = hi                                                # smallest index PROVEN infeasible (counting or solver)

    def probe(idx: int):
        remaining = deadline - time.perf_counter()
        steps_left = 1 if strategy == "descend" else max(1, math.ceil(math.log2(max(hi - lo, 2))) + 1)
        tl = max(1.0, min(remaining, remaining / steps_left * 1.5))
        t1 = time.perf_counter()
        status, cand = solve_level(problem, graph, ratios, float(lad[idx]), q_budget, tl)
        probes.append({"level": float(lad[idx]), "status": status, "seconds": time.perf_counter() - t1})
        return status, cand

    if lo < 0:                                                     # first find any embedding: the top level is plain embedding
        if time.perf_counter() >= deadline:
            return finish(None, lower_from(proven_inf), False, "unknown")
        status, cand = probe(0)
        if status == "feasible":
            best = cand
            lo = int(np.sum(lad >= psi_star(problem, cand.structure, rho) * (1 - TOL))) - 1
        elif status == "infeasible":
            return finish(None, float("inf"), True, "infeasible")
        else:
            return finish(None, lower_from(proven_inf), False, "unknown")

    while hi - lo > 1 and time.perf_counter() < deadline:
        mid = lo + 1 if strategy == "descend" else (lo + hi) // 2
        status, cand = probe(mid)
        if status == "feasible":
            best = cand
            lo = max(mid, int(np.sum(lad >= psi_star(problem, cand.structure, rho) * (1 - TOL))) - 1)
        elif status == "infeasible":
            hi = proven_inf = mid
        else:                                                      # unknown or error: stop trusting anything below this level
            hi = mid

    proven = best is not None and lo + 1 >= proven_inf
    lower = psi_star(problem, best.structure, rho) if proven else lower_from(proven_inf)

    if proven and polish and time.perf_counter() < deadline:       # same level, fewer qubits
        status, cand = solve_level(problem, graph, ratios, psi_star(problem, best.structure, rho) * (1 + TOL), q_budget,
                                   max(deadline - time.perf_counter(), 1.0), minimize_qubits=True)
        probes.append({"level": psi_star(problem, best.structure, rho), "status": f"polish:{status}", "seconds": 0.0})
        if status == "feasible" and cand.n_qubits < best.n_qubits:
            best = cand

    return finish(best, lower, proven, "optimal" if proven else "bounded")


def print_result(res: ExactResult, indent: str = "  ") -> None:
    lo = "inf" if math.isinf(res.psi_lower) else f"{res.psi_lower:.4g}"
    best = "none" if math.isinf(res.psi_best) else f"{res.psi_best:.4g}"
    q = res.candidate.n_qubits if res.candidate is not None else "-"
    print(f"{indent}exact: {res.status}, psi_star in [{lo}, {best}], qubits {q}, {res.seconds:.1f}s, "
          f"{len(res.probes)} solver calls: " + ", ".join(f"{p['level']:.4g}:{p['status']}" for p in res.probes))


# ================================================================================================ checks
def _run_checks():
    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and (not ok or len(detail) < 160) else ""))

    ratios = Ratios(rho=4.0, kappa=2.0)

    # the hand case of r5a1: spins a (h = 8), b (h = 1), J_ab = 6; hardware: a 4-cycle 0-1-3-2 plus qubit 4 attached to 1 and 2
    hw = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3), (1, 4), (4, 2)])
    prob = LogicalProblem.from_dicts({"a": 8.0, "b": 1.0}, {("a", "b"): 6.0})
    expected = {2: 6.0, 3: 6.0, 4: 3.0, 5: 2.0}        # worked out by hand: the hardware is bipartite, so a chain pair with m couplers
                                                        # needs (l_a - 1) + (l_b - 1) + m <= edges among the used qubits

    section("1. Brute force against the values worked out by hand")
    for q, psi in expected.items():
        bf = brute_force(prob, hw, ratios, q)
        check(f"budget {q}: psi_star = {psi}", bf is not None and np.isclose(bf.psi, psi), str(None if bf is None else (bf.psi, bf.n_qubits)))
    check("one qubit is not enough for two spins: no embedding", brute_force(prob, hw, ratios, 1) is None)
    bf5 = brute_force(prob, hw, ratios, 5)
    check("the brute-force embedding is valid and has the claimed psi_star",
          make_candidate(prob, hw, bf5.chains, "bf").embedding.check(prob, hw) == [] and np.isclose(psi_star(prob, make_candidate(prob, hw, bf5.chains, "bf").structure, 4.0), bf5.psi))
    try:
        brute_force(prob, nx.complete_graph(30), ratios, 5)
        refused = False
    except ValueError:
        refused = True
    check("brute force refuses a hardware graph that is too large", refused)

    section("2. Counting lower bound")
    for q, psi in expected.items():
        lb = counting_lower_bound(prob, hw, ratios, q)["psi_lb"]
        check(f"budget {q}: bound {lb:.4g} <= optimum {psi}", lb <= psi + 1e-9)
    check("the bound never gets worse when the budget grows",
          all(counting_lower_bound(prob, hw, ratios, q)["psi_lb"] >= counting_lower_bound(prob, hw, ratios, q + 1)["psi_lb"] - 1e-9 for q in range(2, 6)))
    check("no budget, no embedding: the bound is infinite", math.isinf(counting_lower_bound(prob, hw, ratios, 1)["psi_lb"]))

    if not HAVE_SCIPY:
        print("\nscipy >= 1.9 is not installed: the MILP sections are skipped")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return

    section("3. The MILP against brute force (the model is trusted only if it reproduces exhaustive search)")
    for q, psi in expected.items():
        r = solve_exact(prob, hw, ratios, q, time_limit=30)
        check(f"hand case, budget {q}: exact optimum {psi}", r.proven and np.isclose(r.psi_best, psi), f"{r.status}, {r.psi_best}")
    r5 = solve_exact(prob, hw, ratios, 5, time_limit=30)
    check("the returned embedding is valid, within the budget, and has exactly the reported psi_star",
          r5.candidate.embedding.check(prob, hw) == [] and r5.candidate.n_qubits <= 5 and np.isclose(psi_star(prob, r5.candidate.structure, 4.0), r5.psi_best))
    r1_ = solve_exact(prob, hw, ratios, 1, time_limit=10)
    check("budget 1: proven infeasible", r1_.status == "infeasible" and r1_.candidate is None)

    st, cand = solve_level(prob, hw, ratios, 3.0, 5, 20)
    check("solve_level: level 3 is feasible with 5 qubits", st == "feasible" and cand is not None)
    st, cand = solve_level(prob, hw, ratios, 1.99, 5, 20)
    check("solve_level: level 1.99 is infeasible with 5 qubits (needs 4 couplers)", st == "infeasible")
    st, cand = solve_level(prob, hw, ratios, 6.0, 5, 20, minimize_qubits=True)
    check("solve_level with minimize_qubits: level 6 needs only 2 qubits", st == "feasible" and cand.n_qubits == 2, str(None if cand is None else cand.n_qubits))

    # random small problems on K_{4,4} (8 qubits, bipartite: a triangle needs a chain of length 2)
    k44 = nx.complete_bipartite_graph(4, 4)
    rng = np.random.default_rng(0)
    agree, tri_infeasible = [], None
    for trial in range(3):
        n = 3
        p = LogicalProblem.from_dicts({i: float(rng.normal() * 20) for i in range(n)},
                                      {(i, j): float(rng.normal() * 40) for i in range(n) for j in range(i + 1, n)})
        for q in (3, 4, 6):
            bf = brute_force(p, k44, ratios, q)
            ex = solve_exact(p, k44, ratios, q, time_limit=60)
            lb = counting_lower_bound(p, k44, ratios, q)["psi_lb"]
            if bf is None:
                ok = ex.status == "infeasible"
                if q == 3:
                    tri_infeasible = ok
            else:
                floor = float(level_ladder(p, ratios.rho)[-1])
                if bf.psi >= floor * (1 - 1e-9):
                    ok = ex.proven and np.isclose(ex.psi_best, bf.psi, rtol=1e-9) and lb <= bf.psi + 1e-9
                else:                                   # the true optimum is below the ladder floor, outside what the exact model searches
                    ok = ex.psi_best >= bf.psi - 1e-9 and lb <= bf.psi + 1e-9
            agree.append(ok)
            if not ok:
                print(f"      mismatch: trial {trial}, budget {q}: brute force {None if bf is None else bf.psi}, exact {ex.status} {ex.psi_best}, bound {lb}")
    check(f"triangle problems on K_(4,4): exact = brute force and bound <= optimum in all {len(agree)} cases", all(agree))
    check("a triangle cannot be embedded with 3 qubits on a bipartite chip (proven)", tri_infeasible is True)

    # a path problem on a ladder, with an incumbent
    lad_hw = nx.ladder_graph(3)
    pp = LogicalProblem.from_dicts({0: 30.0, 1: 5.0, 2: 12.0}, {(0, 1): 40.0, (1, 2): 9.0})
    bf = brute_force(pp, lad_hw, ratios, 5)
    inc = make_candidate(pp, lad_hw, {0: (0,), 1: (1,), 2: (2,)}, "given")
    ex_inc = solve_exact(pp, lad_hw, ratios, 5, time_limit=30, incumbent=inc)
    ex_no = solve_exact(pp, lad_hw, ratios, 5, time_limit=30)
    floor_pp = float(level_ladder(pp, ratios.rho)[-1])
    check("path on a ladder: the answer is the same with and without an incumbent, and equals brute force (when above the ladder floor)",
          ex_inc.proven and ex_no.proven and np.isclose(ex_inc.psi_best, ex_no.psi_best)
          and (np.isclose(ex_inc.psi_best, bf.psi) or bf.psi < floor_pp), f"{ex_inc.psi_best}, {ex_no.psi_best}, {bf.psi}, floor {floor_pp}")
    ex_desc = solve_exact(pp, lad_hw, ratios, 5, time_limit=30, incumbent=inc, strategy="descend")
    check("the 'descend' strategy gives the same proven optimum as bisection", ex_desc.proven and np.isclose(ex_desc.psi_best, ex_no.psi_best),
          f"{ex_desc.psi_best}, {ex_no.psi_best}")
    check("with a poor incumbent the result is never worse than the incumbent", ex_inc.psi_best <= psi_star(pp, inc.structure, 4.0) + 1e-9)

    # ------------------------------------------------------------------------------------ real hardware
    section("4. Counting bounds on Zephyr(2,3) and exact optima on small Zephyr pieces (needs dwave_networkx, minorminer)")
    try:
        import dwave_networkx as dnx
        import minorminer  # noqa: F401
    except ImportError as exc:
        print(f"skipped: {exc}")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return
    try:
        from .r3_seeds import make_pool
        from .r4_stage1 import run_stage1
        from .r5a3_anneal import anneal
    except ImportError:
        from r3_seeds import make_pool
        from r4_stage1 import run_stage1
        from r5a3_anneal import anneal

    quick = "quick" in sys.argv
    EXACT_SECONDS = 60.0 if quick else 300.0

    # ---- 4a: the counting bound on the three reference problems, next to the best psi any method has found so far
    zep = dnx.zephyr_graph(2, 3)
    k = np.array([1, 2, 4, 8, 1, 2, 4, 3, 1, 2, 4, 8])
    opf = LogicalProblem.from_dicts({i: 675.0 * k[i] for i in range(12)},
                                    {(i, j): 225.0 * k[i] * k[j] for i in range(12) for j in range(i + 1, 12)})
    rng = np.random.default_rng(0)
    rand = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(8)},
                                     {(i, j): rng.normal() * 100 for i in range(8) for j in range(i + 1, 8)})
    reg = nx.random_regular_graph(3, 20, seed=1)
    sparse = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(20)},
                                       {(a, b): rng.normal() * 100 for a, b in reg.edges})
    # best psi_star seen in the earlier runs (r5a2, r5a3, all methods); budgets are q_ref + 3 and q_ref + 8
    known = [("opf-like K12", opf, {26: 3600.0, 31: 1800.0}), ("random K8", rand, {15: 70.4, 20: 41.5}),
             ("sparse 3-regular, 20 spins", sparse, {23: 132.0, 28: 93.5})]
    print("  counting lower bound on psi_star against the best value found so far (ratio = found / bound; 1 would be optimal)")
    print(f"  {'problem':<30}{'budget':>7}{'bound':>11}{'best found':>12}{'ratio':>8}")
    for name, p, budgets in known:
        for q, found in budgets.items():
            lb = counting_lower_bound(p, zep, ratios, q)["psi_lb"]
            print(f"  {name:<30}{q:>7}{lb:>11.4g}{found:>12.4g}{found / lb:>8.2f}")
            check(f"{name}, budget {q}: the bound does not exceed a value that was actually achieved", lb <= found * (1 + 1e-9))

    # ---- 4b: exact optimum on a small Zephyr piece against the heuristics
    small = dnx.zephyr_graph(1, 3)
    print(f"\n  small hardware: Zephyr(1,3) with {small.number_of_nodes()} qubits and {small.number_of_edges()} couplers; "
          f"exact time limit {EXACT_SECONDS:.0f} s per case")
    rng = np.random.default_rng(5)
    cases = [("dense K5", LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(5)},
                                                    {(i, j): rng.normal() * 100 for i in range(5) for j in range(i + 1, 5)})),
             ("opf-like K6", LogicalProblem.from_dicts({i: 100.0 * (1 + 2 ** (i % 3)) for i in range(6)},
                                                        {(i, j): 20.0 * 2 ** (i % 3) * 2 ** (j % 3) for i in range(6) for j in range(i + 1, 6)}))]
    if not quick:
        g3 = nx.random_regular_graph(3, 8, seed=2)
        cases.append(("sparse 3-regular, 8 spins", LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(8)},
                                                                              {(a, b): rng.normal() * 100 for a, b in g3.edges})))
    print(f"  {'problem':<28}{'budget':>7}{'standard':>10}{'stage 1':>9}{'anneal':>9}{'exact':>10}{'status':>9}{'bound':>9}{'anneal/exact':>14}")
    for name, p in cases:
        pool, info = make_pool(p, small, n_minorminer=6)
        if not pool:
            print(f"  {name}: no standard embedding found on the small piece")
            continue
        for extra in (2, 4):
            budget = info["q_ref"] + extra
            fit = [c for c in pool if c.n_qubits <= budget] or [min(pool, key=lambda c: c.n_qubits)]
            std = min(fit, key=lambda c: (psi_star(p, c.structure, ratios.rho), c.n_qubits))
            s1c, _ = run_stage1(pool, p, small, ratios, slack=extra, kicks=2)
            s1 = min([c for c in s1c if c.n_qubits <= budget] or [std], key=lambda c: (psi_star(p, c.structure, ratios.rho), c.n_qubits))
            an = [anneal(p, small, ratios, std, budget, time_limit=6.0 if quick else 12.0, seed=s)[0] for s in range(3)]
            an_best = min(an, key=lambda c: (psi_star(p, c.structure, ratios.rho), c.n_qubits))
            heur = {"standard": std, "stage 1": s1, "anneal": an_best}
            hp = {m_: psi_star(p, c.structure, ratios.rho) for m_, c in heur.items()}
            inc = min(heur.values(), key=lambda c: (psi_star(p, c.structure, ratios.rho), c.n_qubits))
            ex = solve_exact(p, small, ratios, budget, time_limit=EXACT_SECONDS, incumbent=inc, strategy="descend")
            lb = counting_lower_bound(p, small, ratios, budget)["psi_lb"]
            ratio = hp["anneal"] / ex.psi_best if ex.psi_best > 0 else float("nan")
            print(f"  {name:<28}{budget:>7}{hp['standard']:>10.4g}{hp['stage 1']:>9.4g}{hp['anneal']:>9.4g}{ex.psi_best:>10.4g}{ex.status:>9}"
                  f"{ex.psi_lower:>9.4g}{ratio:>14.3f}")
            print_result(ex, indent="      ")
            check(f"{name}, budget {budget}: the exact embedding is valid and within the budget",
                  ex.candidate is not None and ex.candidate.embedding.check(p, small) == [] and ex.candidate.n_qubits <= budget)
            check(f"{name}, budget {budget}: the exact result is at least as good as the best heuristic", ex.psi_best <= min(hp.values()) * (1 + 1e-9))
            if ex.proven:
                check(f"{name}, budget {budget}: no heuristic beats the proven optimum (a violation would mean a bug in the model)",
                      all(v >= ex.psi_best * (1 - 1e-9) for v in hp.values()))
            check(f"{name}, budget {budget}: the counting bound does not exceed the best known value", lb <= min(list(hp.values()) + [ex.psi_best]) * (1 + 1e-9))
            check(f"{name}, budget {budget}: TARGET the exact search reached a proven optimum within the time limit", ex.proven)

    # ---- 4c: optional, the K8 case on the full block (large model, may well end 'unknown')
    if "try-large" in sys.argv:
        pool, info = make_pool(rand, zep, n_minorminer=6)
        q = info["q_ref"] + 3
        fit = [c for c in pool if c.n_qubits <= q] or [min(pool, key=lambda c: c.n_qubits)]
        inc = min(fit, key=lambda c: (psi_star(rand, c.structure, ratios.rho), c.n_qubits))
        print(f"\n  random K8 on the full Zephyr(2,3) block, budget {q}, 300 s")
        ex = solve_exact(rand, zep, ratios, q, time_limit=300.0, incumbent=inc, strategy="descend")
        print_result(ex)

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()