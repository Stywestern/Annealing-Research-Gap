"""r5a2: the negotiated-congestion engine on the r5a1 template.

r5a1 gave a round-robin reference: every round it re-routes all spins in trouble in index order and raises the overlap
price. That is the simplest thing that works, and it wastes qubits (see the r5a1 output: 25 to 29 qubits where the
standard embedder needs 20 to 23). This engine changes only WHICH SPIN IS RE-ROUTED WHEN, and starts each restart from
a different place:

  1. CONSTRUCTION ORDER. Spins are first placed breadth-first from a start spin, heaviest neighbour first. Every spin
     then has at least one placed neighbour when its turn comes, so its root is chosen by where that neighbour lives and
     not by the (arbitrary) centre of the chip. Heavy spins go first because they need the most room.
  2. REPAIR ORDER. In later rounds the spins in trouble are visited most-overlapped first (heaviest first on ties).
     The spins that cause the most collisions get to move while there is still space, and the others adapt.
  3. RESTARTS. Variant k > 0 picks a random start spin (heavy spins more likely), jitters the prices and cycles the
     overlap price schedule. Variant 0 is deterministic, so a run can be repeated.

Nothing here knows the objective: the engine only sees overlaps and unmet demands, as any engine on EmbeddingEnv does.

Run the checks at the bottom with `python r5a2_negotiated.py` from this folder. Section 3 compares this engine with the
r5a1 round-robin engine, a standard embedder and Stage 1 on three problems and takes about 10 minutes.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import networkx as nx
import numpy as np

try:
    from .r1_core import LogicalProblem, Ratios, psi_star
    from .r5a1_base import EmbeddingEnv, Objective, RoundRobinEngine, anytime, rounding_distortion
except ImportError:
    from r1_core import LogicalProblem, Ratios, psi_star
    from r5a1_base import EmbeddingEnv, Objective, RoundRobinEngine, anytime, rounding_distortion


# ===================================================================================================== ordering
def bfs_order(nbrs: list, weight: np.ndarray, start: int, rng: np.random.Generator | None = None) -> list:
    """Breadth-first order of all spins from `start`. Neighbours are queued heaviest first (random among equals if an
    rng is given). A disconnected rest of the problem starts again from its heaviest remaining spin."""
    n = len(nbrs)
    seen, order = {start}, [start]
    queue = [start]

    def push(i):
        fresh = sorted({j for j, _ in nbrs[i] if j not in seen},
                       key=lambda j: (-weight[j], rng.random() if rng is not None else j))
        for j in fresh:
            seen.add(j)
            order.append(j)
            queue.append(j)

    head = 0
    while len(order) < n:
        if head == len(queue):                       # component exhausted: restart at the heaviest unseen spin
            j = max((x for x in range(n) if x not in seen), key=lambda x: (weight[x], -x))
            seen.add(j)
            order.append(j)
            queue.append(j)
        push(queue[head])
        head += 1
    return order


# ======================================================================================================== engine
@dataclass
class NegotiatedEngine(RoundRobinEngine):
    bfs_start: str = "heaviest"      # "heaviest" (deterministic) or "random" (weighted by spin weight)
    name: str = "negotiated"

    def variant(self, k: int) -> "NegotiatedEngine":
        if k == 0:
            return self
        return replace(self, bfs_start="random", noise=0.3,
                       beta0=(0.5, 1.0, 2.0)[k % 3], growth=(1.4, 1.2, 1.7)[(k // 3) % 3])

    def _start(self, env: EmbeddingEnv) -> int:
        if self.bfs_start == "heaviest":
            return int(np.argmax(env.wn))
        p = env.wn + 0.05                           # small floor so even the lightest spin can start
        return int(env.rng.choice(len(p), p=p / p.sum()))

    def _order(self, env: EmbeddingEnv, todo: list) -> list:
        if any(not c for c in env.model.chains):     # construction phase: some spin has no chain yet
            rank = {i: r for r, i in enumerate(bfs_order(env.nbrs, env.wn, self._start(env), env.rng if self.noise else None))}
            return sorted(todo, key=lambda i: rank[i])
        over = set(env.model.overlap_qubits())       # repair phase: most overlapped first, heaviest first on ties
        jitter = env.rng.random(env.problem.n) * 0.01 if self.noise else np.zeros(env.problem.n)
        return sorted(todo, key=lambda i: (-len(env.model.chains[i] & over), -(env.wn[i] + jitter[i])))

    def solve(self, env: EmbeddingEnv, max_steps: int = 2000) -> bool:
        env.params.beta, env.params.noise = self.beta0, self.noise
        for _ in range(self.max_rounds):
            if env.time_left() <= 0 or env.steps >= max_steps:
                return False
            todo = env.spins_in_trouble()
            if not todo:
                if not env.is_solved():
                    return False
                env.polish()
                return env.is_solved()
            for i in self._order(env, todo):
                env.step(i)
            if env.is_solved():
                env.polish()
                return env.is_solved()
            env.params.beta *= self.growth
        return False


# ================================================================================================ checks
def _run_checks():
    import time

    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and (not ok or len(detail) < 160) else ""))

    ratios = Ratios(rho=4.0, kappa=2.0)

    # ---------------------------------------------------------------------------------- ordering
    section("1. Breadth-first order")
    # path 0-1-2-3 plus a lone spin 4; weights make spin 2 the heaviest
    nb = [[(1, 0)], [(0, 0), (2, 1)], [(1, 1), (3, 2)], [(2, 2)], []]
    wt = np.array([0.1, 0.2, 1.0, 0.3, 0.9])
    order = bfs_order(nb, wt, start=2)
    check("starts at the start spin and visits everybody once", order[0] == 2 and sorted(order) == [0, 1, 2, 3, 4], str(order))
    check("heavier neighbour first: 3 (0.3) before 1 (0.2)", order.index(3) < order.index(1), str(order))
    check("every spin of the connected part follows one of its neighbours",
          all(any(j in order[:r] for j, _ in nb[i]) for r, i in enumerate(order) if r and i != 4), str(order))
    check("the lone spin is placed last, not lost", order[-1] == 4, str(order))
    check("random tie-breaking still gives a permutation",
          sorted(bfs_order(nb, wt, 0, np.random.default_rng(3))) == [0, 1, 2, 3, 4])

    # ------------------------------------------------------------------------------ hand case
    section("2. Engine on the hand case (same problem as r5a1)")
    hw = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3), (1, 4), (4, 2)])
    prob = LogicalProblem.from_dicts({"a": 8.0, "b": 1.0}, {("a", "b"): 6.0})
    eng = NegotiatedEngine()
    check("variant 0 is the engine itself, variant 1 differs", eng.variant(0) is eng and eng.variant(1).bfs_start == "random" and eng.variant(1).noise > 0)
    res = anytime(prob, hw, ratios, eng, q_budget=5, time_limit=10)
    print("trace:", [(round(r["level"], 2), round(r["psi_star"], 2), r["n_qubits"]) for r in res.trace], "| stopped:", res.reason)
    check("a valid embedding with psi_star <= 3 within the budget",
          res.best is not None and res.best.embedding.check(prob, hw) == [] and Objective(prob, ratios).psi(res.best.structure) <= 3 + 1e-9)
    check("the try log records what happened", len(res.tries) >= 1 and all("warm" in t for t in res.tries))

    # ----------------------------------------------------------------------------- real hardware
    section("3. Zephyr comparison (needs dwave_networkx, minorminer; takes about 10 minutes)")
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
    except ImportError:
        from r3_seeds import make_pool
        from r4_stage1 import run_stage1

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

    def best_of(p, cands):
        return min(cands, key=lambda c: (psi_star(p, c.structure, ratios.rho), c.n_qubits))

    def summarize(p, cand):
        if cand is None:
            return None
        rec = Objective(p, ratios).record(cand.structure)
        return {"psi": rec["psi_star"], "q": cand.n_qubits, "D": rec["D_norm_capped"], "cut": rec["cut_small_capped"]}

    def le(a, b):
        """a is at least as good as b (smaller psi); a missing result is never good."""
        return a is not None and b is not None and a["psi"] <= b["psi"] * (1 + 1e-9)

    table = []
    for name, p in (("opf-like K12", opf), ("random K8", rand), ("sparse 3-regular, 20 spins", sparse)):
        pool, info = make_pool(p, zep, n_minorminer=6)
        q0 = info["q_ref"]
        std = best_of(p, pool)
        print(f"\n{name}: q_ref {q0}")

        # every method is compared at the SAME qubit budget q_ref + extra
        for extra in (3, 8):
            budget = q0 + extra
            s1, _ = run_stage1(pool, p, zep, ratios, slack=extra, kicks=2)
            runs = {"standard": std, "stage 1": best_of(p, s1)}
            print(f"  --- budget {budget} (q_ref + {extra}) ---")

            for label, engine in (("round-robin", RoundRobinEngine()), ("negotiated", NegotiatedEngine())):
                res = anytime(p, zep, ratios, engine, q_budget=budget, time_limit=25, seed=0)
                runs[label] = res.best
                first = res.trace[0]["n_qubits"] if res.trace else None
                print(f"  {label}: first embedding {first} qubits, stopped: '{res.reason}' ({res.seconds:.1f}s)")
                for r in res.trace:
                    print(f"      t={r['t']:>5.1f}s  level {r['level']:>9.1f}  psi_star {r['psi_star']:>9.1f}  q {r['n_qubits']}")
                if res.trace:
                    below = [t for t in res.tries if t["level"] < res.trace[0]["level"]]
                    for kind, warm in (("warm", True), ("cold", False)):
                        sel = [t for t in below if t["warm"] == warm]
                        print(f"      tries below the first level, {kind}: {sum(t['solved'] for t in sel)} solved, "
                              f"{sum(t['fits'] for t in sel)} fit the budget, of {len(sel)}")

                # checks that always run: a missing result FAILS instead of being skipped
                check(f"{name} +{extra}: {label} finds an embedding within the budget", res.best is not None, res.reason)
                if res.best is not None:
                    v = Objective(p, ratios).verify(zep, res.best)
                    check(f"{name} +{extra}: {label} result is valid, within budget, and psi agrees with the programmed model",
                          res.best.embedding.check(p, zep) == [] and res.best.n_qubits <= budget and v["psi_agree"] and v["smallest_agree"], str(v))

            sums = {m: summarize(p, c) for m, c in runs.items()}
            check(f"{name} +{extra}: negotiated is at least as good as the standard embedder", le(sums["negotiated"], sums["standard"]))
            check(f"{name} +{extra}: negotiated is at least as good as round-robin", le(sums["negotiated"], sums["round-robin"]))
            check(f"{name} +{extra}: TARGET negotiated is at least as good as stage 1", le(sums["negotiated"], sums["stage 1"]))
            table.append((name, extra, budget, sums))

            if p.n <= 16:
                for m in ("standard", "stage 1", "negotiated"):
                    if runs[m] is not None:
                        d = rounding_distortion(p, runs[m].structure, ratios, bits=5)
                        print(f"      5-bit rounding, {m:<10} psi {sums[m]['psi']:>8.1f}: max energy error "
                              f"{100 * d['max_error_over_range']:.2f}% of range, rank corr {d['rank_corr']:.4f}, ground state kept {d['ground_state_kept']}")

    section("4. Summary at equal budgets (psi_star smaller is better; D_norm from the level procedure; '-' = nothing within the budget)")
    for name, extra, budget, sums in table:
        print(f"\n{name}, budget {budget} (q_ref + {extra})")
        print(f"  {'method':<12}{'psi_star':>12}{'qubits':>8}{'D_norm':>10}  cut small")
        for m in ("standard", "stage 1", "round-robin", "negotiated"):
            r = sums[m]
            print(f"  {m:<12}" + (f"{r['psi']:>12.1f}{r['q']:>8}{r['D']:>10.1f}  {r['cut']}" if r else f"{'-':>12}"))

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()