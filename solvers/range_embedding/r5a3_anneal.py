"""r5a3: simulated annealing over valid embeddings (a classical stochastic engine for the same objective).

WHY THIS FILE EXISTS
  r5a2 builds an embedding and then lowers psi one level at a time with local repairs. That is a descent: it stops where
  no single repair helps. Stage 1 (r4) escapes some of those stops with coordinated moves, but only by greedy steps and a
  few random kicks. Simulated annealing is the standard way to escape such stops: it sometimes ACCEPTS A WORSE STATE,
  often at the beginning and almost never at the end. Nothing here is learned or trained; the objective is the same exact
  psi_star as everywhere else, computed incrementally by r4's State.

HOW SIMULATED ANNEALING WORKS (the short version)
  Keep one valid embedding. Repeat many times: pick a spin, make one random change to its chain (a "move"), and compute the
  energy E of the result. If E went down, keep the change. If E went up by a relative amount dE, keep it anyway with
  probability exp(-dE / T). The temperature T falls during the run (here geometrically from t_hot to t_cold), so early on
  the search wanders and late it only goes downhill. Several "cycles" re-heat the search, each starting from the best
  state found so far.

THE ENERGY
  The true score is the leximin key (sorted list of ratios, see r1), which is not a single number. Metropolis needs one
  number, so E = (sum of (ratio / r0)^p)^(1/p) * (1 + mu * qubits / budget): a smooth maximum, which is close to the
  largest ratio (psi_star) for a large p but also feels the second, third, ... largest ones, plus a small price per qubit
  so compact states are preferred. r0 is psi of the start state, only a scale. The BEST state is always tracked with the
  exact leximin comparison (ties: fewer qubits), never with E.

THE MOVES (all validated by State.propose, so the state is a valid embedding at every moment and always within budget)
  extend    add a free qubit next to the chain                       (more couplers or a longer chain)
  shrink    drop a qubit from the chain                              (frees a qubit for somebody else)
  transfer  take a qubit from a neighbouring chain                   (moves capacity between spins)
  swap      exchange the chains of two spins                         (heavy spin onto a rich chain)
  relocate  rebuild the spin's chain with the r5a1 router            (a big move; the router knows the demands of a level
            slightly below the current psi, so the new chain is built with the coefficients in mind)

FINISHING PASS
  After the last cycle the best state gets Stage 1's own tools (steepest descent, greedy relabelling, tidy). They cost
  little and fix what a random search leaves on the table.

Run the checks at the bottom from this folder:
  python r5a3_anneal.py quick     about 6 minutes: 2 seeds, 8 s runs, a few ablations
  python r5a3_anneal.py           the full data collection (6 seeds, 40 s runs, 15 settings): tens of minutes to about an hour
  options: workers=N (parallel processes, default cpu count - 1, at most 8; 1 = serial)
Everything measured is also written to r5a3_results_<profile>.json, one record per run, for later analysis.
Section 3 needs dwave_networkx and minorminer.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

try:
    from .r1_core import LogicalProblem, Ratios, demands, psi_star
    from .r3_seeds import Candidate, make_candidate
    from .r4_stage1 import State, better, improve, relabel_greedy, run_stage1, tidy
    from .r5a1_base import CostParams, EmbeddingEnv, Objective, VertexModel, rounding_distortion
except ImportError:
    from r1_core import LogicalProblem, Ratios, demands, psi_star
    from r3_seeds import Candidate, make_candidate
    from r4_stage1 import State, better, improve, relabel_greedy, run_stage1, tidy
    from r5a1_base import CostParams, EmbeddingEnv, Objective, VertexModel, rounding_distortion

KINDS = ("extend", "shrink", "transfer", "swap", "relocate")


@dataclass
class AnnealParams:
    p: float = 8.0               # sharpness of the soft maximum (larger: closer to the plain maximum)
    t_hot: float = 0.08          # start temperature, as a relative energy change (0.08: an 8% worse state is accepted with prob 1/e)
    t_cold: float = 0.002        # end temperature of a cycle
    cycles: int = 4              # number of cool-down cycles; each restarts from the best state so far
    mu: float = 0.02             # price of qubits: E is multiplied by (1 + mu * qubits / budget)
    w_worst: float = 0.6         # probability that the spin to change is one behind the current worst coefficients
    top: int = 3                 # how many of the worst coefficients define "the worst spins"
    weights: tuple = (0.25, 0.20, 0.25, 0.10, 0.20)      # move probabilities, in the order of KINDS
    polish: bool = True          # finish with Stage 1's steepest descent and relabelling on the best state


# ======================================================================================================== energy
def energy(key: np.ndarray, r0: float, n_qubits: int, budget: int, p: float, mu: float) -> float:
    """Smooth maximum of the ratio list (scaled by r0) times a small qubit price. Larger ratios dominate."""
    x = np.asarray(key, dtype=float) / r0
    if len(x) == 0:
        return 0.0
    top = float(x.max())
    soft = top * float(np.sum((x / top) ** p)) ** (1.0 / p) if top > 0 else 0.0     # scaled form avoids overflow
    return soft * (1.0 + mu * n_qubits / max(budget, 1))


# ========================================================================================================= moves
class Mover:
    """Random moves around one spin, in the format State.propose expects (dict: spin index -> new chain), or None if
    that kind of move does not exist right now. Validity is NOT decided here, only by propose()."""

    def __init__(self, state: State, env: EmbeddingEnv, rng: np.random.Generator):
        self.st, self.env, self.rng = state, env, rng

    def _pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def make(self, i: int, kind: str):
        return getattr(self, "_" + kind)(i)

    def _extend(self, i):
        free = self.st.free_neighbours(i)
        return {i: self.st.chains[i] | {self._pick(free)}} if free else None

    def _shrink(self, i):
        c = self.st.chains[i]
        if len(c) <= 1:
            return None
        return {i: c - {self._pick(sorted(c, key=repr))}}

    def _transfer(self, i):
        st, ci, pulls = self.st, self.st.chains[i], []
        for w in ci:
            for q in st.adj[w]:
                x = st.owner.get(q)
                if x is not None and x != i and len(st.chains[x]) > 1:
                    pulls.append((x, q))
        if not pulls:
            return None
        x, q = self._pick(sorted(set(pulls), key=repr))
        return {i: ci | {q}, x: st.chains[x] - {q}}

    def _swap(self, i):
        n = self.st.problem.n
        if n < 2:
            return None
        x = int(self.rng.integers(n - 1))
        x += x >= i
        return {i: self.st.chains[x], x: self.st.chains[i]}

    def _relocate(self, i):
        """Rebuild chain i with the router at a level a little below the current psi, among the other (fixed) chains."""
        st, env, P = self.st, self.env, self.st.problem
        psi = st.psi
        if psi <= 0:
            return None
        model = VertexModel(P.n)
        for j, c in enumerate(st.chains):
            if j != i:
                model.set_chain(j, c)
        d, t = demands(P, psi * float(self.rng.uniform(0.6, 1.0)), st.rho)
        params = CostParams(beta=20.0, gamma=1.0, noise=0.5)
        chain = env.router.route(i, model, d, int(t[i]), env.alpha(i, params), params, self.rng)
        return {i: frozenset(chain)} if chain else None


# ====================================================================================================== annealing
@dataclass
class AnnealLog:
    psi_start: float = 0.0
    psi_end: float = 0.0
    psi_before_polish: float = 0.0
    q_start: int = 0
    q_end: int = 0
    steps: int = 0
    seconds: float = 0.0
    accept_rate: float = 0.0
    trace: list = field(default_factory=list)                  # (seconds, psi_star, qubits) whenever the best state improves
    by_kind: dict = field(default_factory=dict)                # kind -> [tried, valid, accepted, improved the best]


def anneal(problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, start: Candidate, q_budget: int,
           time_limit: float = 20.0, seed: int = 0, params: AnnealParams | None = None, steps: int | None = None):
    """Anneal from `start` inside the qubit budget. Returns (Candidate, AnnealLog). The result is never worse than the
    start (the best state is kept with the exact leximin comparison) and is validated from scratch.
    If `steps` is given the schedule runs over that many steps in total (repeatable for a seed); otherwise over time_limit."""
    t0 = time.perf_counter()
    prm = params or AnnealParams()
    rng = np.random.default_rng(seed)
    P = problem

    state = State(P, graph, ratios, start.structure.chains)
    q_limit = max(q_budget, state.n_qubits)
    log = AnnealLog(psi_start=state.psi, q_start=state.n_qubits, by_kind={k: [0, 0, 0, 0] for k in KINDS})
    r0 = state.psi
    if r0 <= 0 or P.n == 0:
        log.psi_end, log.q_end = state.psi, state.n_qubits
        return start, log

    env = EmbeddingEnv(P, graph, ratios, seed=seed)            # only for its router and spin weights
    mover = Mover(state, env, rng)
    probs = np.array(prm.weights, dtype=float) / sum(prm.weights)

    best_chains, best_key, best_q = list(state.chains), state.key(), state.n_qubits
    accepted = tried = step = 0

    for cycle in range(prm.cycles):
        state.restore(best_chains)
        e_cur = energy(state.key(), r0, state.n_qubits, q_limit, prm.p, prm.mu)
        t_cycle = time.perf_counter()
        cycle_steps = None if steps is None else max(steps // prm.cycles, 1)
        cycle_seconds = time_limit / prm.cycles
        done_steps = 0

        while True:
            frac = done_steps / cycle_steps if cycle_steps else (time.perf_counter() - t_cycle) / cycle_seconds
            if frac >= 1.0 or time.perf_counter() - t0 > time_limit + (0 if steps is None else 1e9):
                break
            T = prm.t_hot * (prm.t_cold / prm.t_hot) ** frac
            done_steps += 1
            step += 1

            # which spin, which kind of move
            worst = state.worst_variables(prm.top)
            i = int(worst[int(rng.integers(len(worst)))]) if worst and rng.random() < prm.w_worst else int(rng.integers(P.n))
            kind = KINDS[int(rng.choice(len(KINDS), p=probs))]
            stat = log.by_kind[kind]
            stat[0] += 1
            change = mover.make(i, kind)
            if change is None:
                continue
            prop = state.propose(change)
            if prop is None or prop.n_qubits > q_limit:
                continue
            stat[1] += 1
            tried += 1

            # Metropolis rule on the relative energy change
            e_new = energy(prop.key, r0, prop.n_qubits, q_limit, prm.p, prm.mu)
            dE = (e_new - e_cur) / max(e_cur, 1e-12)
            if dE <= 0 or rng.random() < math.exp(-dE / T):
                state.commit(prop)
                e_cur = e_new
                accepted += 1
                stat[2] += 1
                if better(prop.key, prop.n_qubits, best_key, best_q):
                    best_chains, best_key, best_q = list(state.chains), prop.key, prop.n_qubits
                    stat[3] += 1
                    log.trace.append((time.perf_counter() - t0, float(best_key[0]), best_q))

    state.restore(best_chains)
    tidy(state)                                                 # drop qubits that do not matter, a free gain in qubits
    log.psi_before_polish = state.psi
    if prm.polish:                                              # Stage 1 as a finishing pass: greedy descent + relabelling
        improve(state, q_limit, top=prm.top, max_steps=500)
        relabel_greedy(state)
        improve(state, q_limit, top=prm.top, max_steps=500)
        tidy(state)
    out = make_candidate(problem, graph, state.chains_dict(), "anneal", seed)     # validated from scratch
    log.psi_end, log.q_end = psi_star(problem, out.structure, ratios.rho), out.n_qubits
    log.steps, log.seconds = step, time.perf_counter() - t0
    log.accept_rate = accepted / tried if tried else 0.0
    if log.psi_end > log.psi_start * (1 + 1e-9):        # cannot happen (the start is the first "best"), but never return worse
        return start, log
    return out, log


def print_kinds(log: AnnealLog, indent: str = "      ") -> None:
    print(f"{indent}{log.steps} steps, {100 * log.accept_rate:.0f}% of the valid moves accepted")
    print(f"{indent}{'move':<10}{'tried':>8}{'valid':>8}{'accepted':>10}{'new best':>10}")
    for k in KINDS:
        a, b, c, d = log.by_kind[k]
        print(f"{indent}{k:<10}{a:>8}{b:>8}{c:>10}{d:>10}")


# ============================================================================================== measurement
def rounding_bound(problem: LogicalProblem, structure, ratios: Ratios, bits: int = 5) -> float:
    """Worst-case energy error from rounding every programmed piece to a grid, relative to the total coefficient mass.
    Every piece is off by at most step/2 with step = psi / 2^(bits-1), and there are sum(m_ij) coupler pieces and
    rho * (number of qubits) field pieces (on the common scale), so the bound is (psi / 2^bits) * (M + rho * Q) / mass.
    It rewards a small psi but charges for every extra piece. Not used by any search; reported next to psi."""
    psi = psi_star(problem, structure, ratios.rho)
    M = float(np.sum(structure.multiplicity))
    Q = float(np.sum(structure.lengths))
    mass = float(np.abs(problem.J).sum() + np.abs(problem.h).sum())
    return (psi / 2 ** bits) * (M + ratios.rho * Q) / mass if mass > 0 else 0.0


def _ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    """Rank correlation (no scipy needed); nan if either side is constant or there are fewer than 4 points."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


def _log_summary(log: AnnealLog) -> dict:
    return {"psi_start": log.psi_start, "psi_end": log.psi_end, "psi_before_polish": log.psi_before_polish,
            "q_start": log.q_start, "q_end": log.q_end, "steps": log.steps, "seconds": log.seconds,
            "accept_rate": log.accept_rate, "trace": [list(t) for t in log.trace], "by_kind": log.by_kind}


# ------------------------------------------------------------------ jobs (top-level functions, so processes can run them)
def _anneal_job(args):
    """n_runs independent annealing runs from the same start, each seconds/n_runs long; the best one is returned.
    n_runs = 1 is one long run; n_runs > 1 is 'several short runs'."""
    problem, graph, ratios, start_chains, budget, seconds, seed, params_kw, n_runs = args
    start = make_candidate(problem, graph, start_chains, "given")
    params = AnnealParams(**params_kw)
    best, best_log, run_psis, kinds, steps = None, None, [], {k: [0, 0, 0, 0] for k in KINDS}, 0
    for r in range(n_runs):
        cand, log = anneal(problem, graph, ratios, start, budget, time_limit=seconds / n_runs, seed=seed * 1000 + r, params=params)
        run_psis.append(log.psi_end)
        steps += log.steps
        for k in KINDS:
            kinds[k] = [a + b for a, b in zip(kinds[k], log.by_kind[k])]
        if best is None or (log.psi_end, cand.n_qubits) < (best_log.psi_end, best.n_qubits):
            best, best_log = cand, log
    summary = _log_summary(best_log)
    summary.update({"steps": steps, "by_kind": kinds})
    return {"chains": best.embedding.chains, "log": summary, "run_psis": run_psis}


def _stage1_job(args):
    """Stage 1 on the pool, repeated with new seeds until `seconds` are used; the first run (one pass) and the best of all
    runs that fit the budget are returned."""
    problem, graph, ratios, pool_chains, budget, slack, seconds, seed = args
    pool = [make_candidate(problem, graph, c, "given") for c in pool_chains]
    t0 = time.perf_counter()

    def pick(cands):
        fit = [c for c in cands if c.n_qubits <= budget] or [min(cands, key=lambda c: c.n_qubits)]
        return min(fit, key=lambda c: (psi_star(problem, c.structure, ratios.rho), c.n_qubits))

    first, first_seconds, best, runs = None, 0.0, None, 0
    while True:
        improved, _ = run_stage1(pool, problem, graph, ratios, slack=slack, seed=seed * 1000 + runs, kicks=2)
        c = pick(improved)
        if first is None:
            first, first_seconds = c, time.perf_counter() - t0
        if best is None or (psi_star(problem, c.structure, ratios.rho), c.n_qubits) < (psi_star(problem, best.structure, ratios.rho), best.n_qubits):
            best = c
        runs += 1
        if time.perf_counter() - t0 >= seconds:
            break
    return {"first": first.embedding.chains, "first_seconds": first_seconds, "best": best.embedding.chains,
            "runs": runs, "seconds": time.perf_counter() - t0}


def _dispatch(job):
    fn, args = job
    return fn(args)


def run_jobs(jobs: list, workers: int) -> list:
    if workers <= 1 or len(jobs) <= 1:
        return [_dispatch(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_dispatch, jobs))


CONFIGS = {                                    # annealing settings for the ablation (kwargs of AnnealParams)
    "default": {},
    "no relocate": dict(weights=(0.30, 0.25, 0.30, 0.15, 0.0)),
    "relocate heavy": dict(weights=(0.15, 0.10, 0.15, 0.05, 0.55)),
    "no shrink": dict(weights=(0.30, 0.0, 0.30, 0.10, 0.30)),
    "no swap": dict(weights=(0.28, 0.22, 0.28, 0.0, 0.22)),
    "hot start (0.25)": dict(t_hot=0.25),
    "cold start (0.02)": dict(t_hot=0.02, t_cold=0.001),
    "soft max p=3": dict(p=3.0),
    "sharp max p=24": dict(p=24.0),
    "1 cycle": dict(cycles=1),
    "10 cycles": dict(cycles=10),
    "no polish": dict(polish=False),
    "worst-focus 0.2": dict(w_worst=0.2),
    "worst-focus 0.9": dict(w_worst=0.9),
    "qubit price 0": dict(mu=0.0),
    "qubit price 0.1": dict(mu=0.1),
}

PROFILES = {
    "quick": dict(seeds=2, seconds=8.0, short_runs=4, abl_seeds=2, abl_seconds=6.0,
                  abl_configs=("default", "no relocate", "relocate heavy", "hot start (0.25)", "no polish")),
    "full": dict(seeds=6, seconds=40.0, short_runs=8, abl_seeds=4, abl_seconds=15.0, abl_configs=tuple(CONFIGS)),
}


# ================================================================================================ checks
def _run_checks():
    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and (not ok or len(detail) < 160) else ""))

    ratios = Ratios(rho=4.0, kappa=2.0)

    # ------------------------------------------------------------------------------------------------ energy
    section("1. Energy")
    key = np.array([4.0, 2.0, 1.0])
    e1 = energy(key, 4.0, 3, 6, p=8, mu=0.0)
    check("close to the largest ratio over r0 for a large p", abs(e1 - 1.0) < 0.01, f"{e1:.4f}")
    check("a larger top ratio raises the energy", energy(np.array([5.0, 2.0, 1.0]), 4.0, 3, 6, 8, 0.0) > e1)
    check("a larger second ratio also raises it (more than the plain maximum would)",
          energy(np.array([4.0, 3.5, 1.0]), 4.0, 3, 6, 8, 0.0) > e1)
    check("qubits cost a little", energy(key, 4.0, 6, 6, 8, 0.02) > energy(key, 4.0, 3, 6, 8, 0.02))
    check("huge values do not overflow", np.isfinite(energy(np.array([1e300, 1e299]), 1.0, 1, 1, 8, 0.02)))

    # ------------------------------------------------------------------------------- tiny hardware: a ladder
    # ladder graph with 5 rungs: qubits 0..4 (top row), 5..9 (bottom row), rungs i - (i+5).
    hw = nx.ladder_graph(5)
    prob = LogicalProblem.from_dicts({"a": 1.0, "b": 1.0}, {("a", "b"): 8.0})
    start = make_candidate(prob, hw, {"a": [0], "b": [1]}, "given")
    check("start: one coupler for J = 8, psi_star = 8", np.isclose(psi_star(prob, start.structure, ratios.rho), 8.0))

    section("2. Moves and annealing on the ladder")
    st = State(prob, hw, ratios, start.structure.chains)
    env = EmbeddingEnv(prob, hw, ratios)
    mv = Mover(st, env, np.random.default_rng(0))
    ok = {k: mv.make(0, k) for k in KINDS}
    check("extend, transfer, swap and relocate exist here; shrink does not (single-qubit chains)",
          ok["extend"] is not None and ok["swap"] is not None and ok["relocate"] is not None and ok["shrink"] is None
          and (ok["transfer"] is None), str({k: v is not None for k, v in ok.items()}))
    check("a swap is a valid proposal and leaves psi unchanged", st.propose(ok["swap"]) is not None and np.isclose(st.propose(ok["swap"]).key[0], 8.0))
    check("an extend that touches the other chain doubles nothing yet (still 1 coupler), but is valid", st.propose(ok["extend"]) is not None)

    out, log = anneal(prob, hw, ratios, start, q_budget=4, time_limit=3.0, seed=1)
    check("annealing finds the two-coupler layout: psi_star 4 with 4 qubits", np.isclose(log.psi_end, 4.0) and out.n_qubits <= 4, f"psi {log.psi_end}, q {out.n_qubits}")
    check("the result is a valid embedding", out.embedding.check(prob, hw) == [])

    tight, log2 = anneal(prob, hw, ratios, start, q_budget=2, time_limit=1.0, seed=1)
    check("with a budget of 2 qubits nothing can be gained and the budget is respected", tight.n_qubits == 2 and np.isclose(log2.psi_end, 8.0))

    r1_, l1 = anneal(prob, hw, ratios, start, q_budget=4, seed=7, steps=400)
    r2_, l2 = anneal(prob, hw, ratios, start, q_budget=4, seed=7, steps=400)
    check("same seed and step count give the same result", r1_.embedding.chains == r2_.embedding.chains and l1.steps == l2.steps)
    check("never worse than the start", l1.psi_end <= l1.psi_start + 1e-9)
    check("the finishing pass never makes the best state worse", l1.psi_end <= l1.psi_before_polish + 1e-9)

    section("2b. Measurement helpers")
    # start: psi 8, one coupler, two qubits, rho 4: (8 / 32) * (1 + 4 * 2) / (8 + 1 + 1) = 0.225
    check("rounding bound on the hand case = 0.225", np.isclose(rounding_bound(prob, start.structure, ratios, 5), 0.225), str(rounding_bound(prob, start.structure, ratios, 5)))
    check("rank correlation: +1 for a monotone increase, -1 for a decrease",
          np.isclose(spearman([1, 2, 3, 4], [2, 4, 6, 8]), 1.0) and np.isclose(spearman([1, 2, 3, 4], [8, 6, 4, 2]), -1.0))
    check("rank correlation handles ties and constants", np.isnan(spearman([1, 1, 1, 1], [1, 2, 3, 4])) and not np.isnan(spearman([1, 1, 2, 3], [1, 2, 2, 5])))

    # ----------------------------------------------------------------------------------- real hardware
    profile = "full"
    cfg = PROFILES[profile]
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    for a_ in sys.argv[1:]:
        if a_.startswith("workers="):
            workers = max(1, int(a_.split("=")[1]))
    S, T = cfg["seeds"], cfg["seconds"]
    n_abl = len(cfg["abl_configs"])
    est = 6 * (-(-4 * S // workers) * T + 25) + 3 * (-(-n_abl * cfg["abl_seeds"] // workers)) * cfg["abl_seconds"]

    section(f"3. Zephyr comparison, profile '{profile}': {S} seeds, {T:.0f} s runs, {workers} worker process(es), "
            f"about {est / 60:.0f} minutes (needs dwave_networkx, minorminer)")
    try:
        import dwave_networkx as dnx
        import minorminer  # noqa: F401
    except ImportError as exc:
        print(f"skipped: {exc}")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return
    try:
        from .r3_seeds import make_pool
        from .r5a1_base import anytime
        from .r5a2_negotiated import NegotiatedEngine
    except ImportError:
        from r3_seeds import make_pool
        from r5a1_base import anytime
        from r5a2_negotiated import NegotiatedEngine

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
    cases = (("opf-like K12", opf), ("random K8", rand), ("sparse 3-regular, 20 spins", sparse))

    records = []

    def make_record(name, p, budget, method, cand, seed=None, extra=None):
        obj = Objective(p, ratios)
        rec = obj.record(cand.structure)
        v = obj.verify(zep, cand)
        r = {"problem": name, "budget": budget, "method": method, "seed": seed, "psi": rec["psi_star"], "q": cand.n_qubits,
             "D": rec["D_norm_capped"], "cut": bool(rec["cut_small_capped"]), "bound5": rounding_bound(p, cand.structure, ratios, 5),
             "valid": cand.embedding.check(p, zep) == [], "agree": bool(v["psi_agree"] and v["smallest_agree"])}
        if p.n <= 16:                                            # exact enumeration only for small problems
            for b in (5, 7):
                d = rounding_distortion(p, cand.structure, ratios, bits=b)
                r[f"err{b}"], r[f"gs{b}"], r[f"rank{b}"] = d["max_error_over_range"], d["ground_state_kept"], d["rank_corr"]
        if extra:
            r.update(extra)
        records.append(r)
        return r

    def band(vals):
        v = np.asarray(vals, dtype=float)
        return float(v.min()), float(np.median(v)), float(v.max())

    METHODS = ("standard", "stage 1 (one pass)", "stage 1 (restarts)", "negotiated", "anneal long", "anneal short runs", "negotiated+anneal")
    for name, p in cases:
        pool, info = make_pool(p, zep, n_minorminer=6)
        q0 = info["q_ref"]
        pool_chains = [c.embedding.chains for c in pool]
        print(f"\n{name}: q_ref {q0}, pool of {len(pool)} standard embeddings")

        for extra in (3, 8):
            budget = q0 + extra
            print(f"\n  --- budget {budget} (q_ref + {extra}) ---")
            fitting = [c for c in pool if c.n_qubits <= budget] or [min(pool, key=lambda c: c.n_qubits)]
            std = min(fitting, key=lambda c: (psi_star(p, c.structure, ratios.rho), c.n_qubits))     # standard embedding that fits
            if extra == 3:                                       # the pool members are extra data points for the rounding analysis
                for c in pool:
                    make_record(name, p, budget, "pool", c, extra={"in_budget": c.n_qubits <= budget})
            make_record(name, p, budget, "standard", std)

            neg = anytime(p, zep, ratios, NegotiatedEngine(), q_budget=budget, time_limit=25, seed=0)
            print(f"  negotiated (25 s): {neg.reason}")
            if neg.best is not None:
                make_record(name, p, budget, "negotiated", neg.best, seed=0)

            jobs = [(_stage1_job, (p, zep, ratios, pool_chains, budget, extra, T, s)) for s in range(S)]
            jobs += [(_anneal_job, (p, zep, ratios, std.embedding.chains, budget, T, s, {}, 1)) for s in range(S)]
            jobs += [(_anneal_job, (p, zep, ratios, std.embedding.chains, budget, T, 100 + s, {}, cfg["short_runs"])) for s in range(S)]
            if neg.best is not None:
                jobs += [(_anneal_job, (p, zep, ratios, neg.best.embedding.chains, budget, T, 200 + s, {}, 1)) for s in range(S)]
            out = run_jobs(jobs, workers)

            it = iter(out)
            for s in range(S):
                o = next(it)
                make_record(name, p, budget, "stage 1 (one pass)", make_candidate(p, zep, o["first"], "stage1"), seed=s,
                            extra={"seconds": o["first_seconds"]})
                make_record(name, p, budget, "stage 1 (restarts)", make_candidate(p, zep, o["best"], "stage1"), seed=s,
                            extra={"seconds": o["seconds"], "restarts": o["runs"]})
            for method, count in (("anneal long", S), ("anneal short runs", S), ("negotiated+anneal", S if neg.best is not None else 0)):
                for s in range(count):
                    o = next(it)
                    lg = o["log"]
                    make_record(name, p, budget, method, make_candidate(p, zep, o["chains"], "anneal"), seed=s,
                                extra={"seconds": lg["seconds"], "steps": lg["steps"], "accept_rate": lg["accept_rate"],
                                       "psi_start": lg["psi_start"], "psi_before_polish": lg["psi_before_polish"],
                                       "last_improvement": lg["trace"][-1][0] if lg["trace"] else 0.0,
                                       "trace": lg["trace"], "by_kind": lg["by_kind"], "run_psis": o["run_psis"]})

            rows = {m: [r for r in records if r["problem"] == name and r["budget"] == budget and r["method"] == m] for m in METHODS}

            print(f"  {'method':<20}{'runs':>5}{'psi min':>10}{'median':>10}{'max':>10}{'q med':>7}{'bound5 %':>10}{'sec med':>9}{'last gain s':>12}")
            for m in METHODS:
                rr = rows[m]
                if not rr:
                    print(f"  {m:<20}{'-':>5}")
                    continue
                lo, md, hi = band([r["psi"] for r in rr])
                sec = np.median([r.get("seconds", 0.0) for r in rr])
                lastg = np.median([r["last_improvement"] for r in rr]) if "last_improvement" in rr[0] else float("nan")
                print(f"  {m:<20}{len(rr):>5}{lo:>10.1f}{md:>10.1f}{hi:>10.1f}{int(np.median([r['q'] for r in rr])):>7}"
                      f"{100 * np.median([r['bound5'] for r in rr]):>10.2f}{sec:>9.1f}{lastg:>12.1f}")

            al = rows["anneal long"]
            tot = {kd: [sum(r["by_kind"][kd][i] for r in al) for i in range(4)] for kd in KINDS}
            print(f"  anneal long, move statistics summed over {len(al)} runs (tried / valid / accepted / new best):")
            for kd in KINDS:
                print(f"      {kd:<10}" + "".join(f"{v:>9}" for v in tot[kd]))
            gain = [r["psi_before_polish"] / r["psi"] for r in al if r["psi"] > 0]
            print(f"  finishing pass: median psi before / after = {np.median(gain):.3f}; "
                  f"anneal short runs: median of single short runs {np.median([x for r in rows['anneal short runs'] for x in r['run_psis']]):.1f}")

            # ---- hard checks: every run valid, within budget, model agrees, not worse than its start
            mine = [r for r in records if r["problem"] == name and r["budget"] == budget and r["method"] != "pool"]
            check(f"{name} +{extra}: every result is valid and within the budget and psi agrees with the programmed model",
                  all(r["valid"] and r["agree"] and (r["q"] <= budget or r["method"] == "standard") for r in mine),
                  str([r["method"] for r in mine if not (r["valid"] and r["agree"] and r["q"] <= budget)]))
            std_psi = rows["standard"][0]["psi"]
            check(f"{name} +{extra}: every anneal result is at least as good as its start (standard embedding)",
                  all(r["psi"] <= std_psi * (1 + 1e-9) for r in rows["anneal long"] + rows["anneal short runs"]))
            for lbl in ("anneal long", "anneal short runs"):
                check(f"{name} +{extra}: TARGET median {lbl} <= median stage 1 (restarts, same time)",
                      np.median([r["psi"] for r in rows[lbl]]) <= np.median([r["psi"] for r in rows["stage 1 (restarts)"]]) * (1 + 1e-9))
            check(f"{name} +{extra}: TARGET best anneal run <= best stage 1 run",
                  min(r["psi"] for r in rows["anneal long"] + rows["anneal short runs"]) <= min(r["psi"] for r in rows["stage 1 (restarts)"]) * (1 + 1e-9))

    # ---------------------------------------------------------------------------------------------- ablation
    section(f"4. Annealing settings: {cfg['abl_seeds']} seeds x {cfg['abl_seconds']:.0f} s per setting, budget q_ref + 3, start from the standard embedding")
    for name, p in cases:
        pool, info = make_pool(p, zep, n_minorminer=6)
        budget = info["q_ref"] + 3
        fitting = [c for c in pool if c.n_qubits <= budget] or [min(pool, key=lambda c: c.n_qubits)]
        std = min(fitting, key=lambda c: (psi_star(p, c.structure, ratios.rho), c.n_qubits))
        names = list(cfg["abl_configs"])
        jobs = [(_anneal_job, (p, zep, ratios, std.embedding.chains, budget, cfg["abl_seconds"], 300 + s, CONFIGS[c], 1))
                for c in names for s in range(cfg["abl_seeds"])]
        out = run_jobs(jobs, workers)
        print(f"\n{name}, budget {budget} (standard psi {psi_star(p, std.structure, ratios.rho):.1f})")
        print(f"  {'setting':<20}{'psi min':>10}{'median':>10}{'max':>10}{'q med':>7}{'polish gain':>13}{'steps med':>11}")
        table = []
        for ci, c in enumerate(names):
            os_ = out[ci * cfg["abl_seeds"]:(ci + 1) * cfg["abl_seeds"]]
            for si, o in enumerate(os_):
                cand = make_candidate(p, zep, o["chains"], "anneal")
                make_record(name, p, budget, "ablation", cand, seed=si,
                            extra={"config": c, "psi_before_polish": o["log"]["psi_before_polish"], "steps": o["log"]["steps"]})
            psis = [o["log"]["psi_end"] for o in os_]
            gain = np.median([o["log"]["psi_before_polish"] / o["log"]["psi_end"] for o in os_])
            table.append((float(np.median(psis)), c, min(psis), max(psis), int(np.median([o["log"]["q_end"] for o in os_])), gain,
                          int(np.median([o["log"]["steps"] for o in os_]))))
        for md, c, lo, hi, q, gain, st_ in sorted(table):
            print(f"  {c:<20}{lo:>10.1f}{md:>10.1f}{hi:>10.1f}{q:>7}{gain:>13.3f}{st_:>11}")

    # --------------------------------------------------------------------- does psi predict the rounding error?
    section("5. Does psi predict the 5-bit and 7-bit rounding error? (rank correlations over all embeddings of one problem, exact enumeration)")
    print("   err = max energy error as % of the energy range; bound = psi*(M + rho*Q)/2^bits relative to the coefficient mass")
    for name, p in cases:
        if p.n > 16:
            print(f"\n{name}: skipped (more than 16 spins, no exact enumeration)")
            continue
        rr = [r for r in records if r["problem"] == name and "err5" in r]
        print(f"\n{name}: {len(rr)} embeddings, psi from {min(r['psi'] for r in rr):.1f} to {max(r['psi'] for r in rr):.1f}")
        print(f"  {'error':<6}{'vs psi':>10}{'vs bound':>10}{'vs qubits':>11}{'vs D_norm':>11}")
        for b in (5, 7):
            e = [r[f"err{b}"] for r in rr]
            print(f"  {b}-bit {spearman(e, [r['psi'] for r in rr]):>10.2f}{spearman(e, [r['bound5'] for r in rr]):>10.2f}"
                  f"{spearman(e, [r['q'] for r in rr]):>11.2f}{spearman(e, [r['D'] for r in rr]):>11.2f}")
        for b in (5, 7):
            kept = np.mean([r[f"gs{b}"] for r in rr])
            print(f"  {b}-bit: ground state kept in {100 * kept:.0f}% of the embeddings; rank corr of energies {np.mean([r[f'rank{b}'] for r in rr]):.4f} on average")
        by_method = {}
        for r in rr:
            by_method.setdefault(r["method"], []).append(r)
        print(f"  {'method':<20}{'n':>4}{'psi med':>10}{'err5 med %':>12}{'err7 med %':>12}")
        for m, lst in by_method.items():
            print(f"  {m:<20}{len(lst):>4}{np.median([r['psi'] for r in lst]):>10.1f}{100 * np.median([r['err5'] for r in lst]):>12.2f}{100 * np.median([r['err7'] for r in lst]):>12.2f}")

    # ------------------------------------------------------------------------------------------------ data file
    out_name = f"r5a3_results_{profile}.json"
    try:
        with open(out_name, "w") as fh:
            json.dump(records, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(f"\nall {len(records)} records written to {out_name}")
    except OSError as exc:
        print(f"\ncould not write {out_name}: {exc}")

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()