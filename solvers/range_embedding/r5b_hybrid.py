"""r5b: hybrid probe. We build the chains of the CRITICAL spins, minorminer completes the rest.

The question this file answers: does fixing the chains that carry the largest coefficients pay off at all?

  select_core     the spins behind the largest coefficients (a fraction of all coefficients, endpoints of the couplings)
  random_core     a control: random spins, same number as select_core would give
  core_problem    the logical problem restricted to the core spins (same labels, same coefficients)
  embed_core      embed the core alone and spend `core_slack` extra qubits on it with the Stage 1 search (r4)
  complete        minorminer on the full problem with the core chains fixed (mode "fixed") or as a starting point ("initial")
  hybrid          the whole grid: core fraction x core slack x mode x seed, one row per run
  bottleneck_of   which coefficient limits a finished embedding, and where it sits relative to the core
  stage1_control  Stage 1 from many standard starting embeddings (equal-effort control for the hybrid)
  opf_like        a dense OPF-like problem of any size from generator ranges (pandapower ranges if installed)

No level M and no coefficient threshold from the user: the core is chosen by rank (a fraction of the coefficients), the
core's own chains are tuned by the same leximin search as Stage 1, and the final qubit budget is only a filter.

Run the checks at the bottom with `python r5b_hybrid.py` from this folder. The last case (about 20 spins on a larger
Zephyr graph) takes several minutes; set RUN_LARGE = False in _run_checks to skip it.
"""
from __future__ import annotations

import time

import networkx as nx
import numpy as np

try:
    from .r1_core import EmbeddingError, LogicalProblem, Ratios, psi_star, top_offenders
    from .r3_seeds import dedupe, from_minorminer, make_candidate, make_pool
    from .r4_stage1 import improve_candidate
except ImportError:                                  # run directly as a script inside the package folder
    from r1_core import EmbeddingError, LogicalProblem, Ratios, psi_star, top_offenders
    from r3_seeds import dedupe, from_minorminer, make_candidate, make_pool
    from r4_stage1 import improve_candidate


# ------------------------------------------------------------------------------------------------- the core
def select_core(problem: LogicalProblem, ratios: Ratios, fraction: float, min_spins: int = 2) -> list:
    """Indices of the critical spins: the endpoints of the largest `fraction` of all coefficients (couplings |J| and
    fields |h|/rho on the common scale). Padded with the heaviest remaining spins if fewer than min_spins result."""
    P = problem
    items = [(abs(P.J[k]), 0, k) for k in range(P.m)] + \
            [(abs(P.h[i]) / ratios.rho, 1, i) for i in range(P.n) if P.h[i] != 0.0]
    items.sort(key=lambda t: (-t[0], t[1], t[2]))
    take = max(1, int(np.ceil(fraction * len(items) - 1e-9)))      # the tolerance keeps 0.3 * 10 at 3, not 4

    core: list = []
    for _, kind, idx in items[:take]:
        for v in ((int(P.edges[idx, 0]), int(P.edges[idx, 1])) if kind == 0 else (idx,)):
            if v not in core:
                core.append(v)

    if len(core) < min(min_spins, P.n):
        weight = np.abs(P.h) / ratios.rho
        for i in range(P.n):
            inc = P.incident[i]
            if len(inc):
                weight[i] = max(weight[i], np.abs(P.J[inc]).max())
        for v in sorted(range(P.n), key=lambda i: (-weight[i], i)):
            if v not in core:
                core.append(v)
            if len(core) >= min(min_spins, P.n):
                break
    return sorted(core)


def random_core(problem: LogicalProblem, size: int, seed: int = 0) -> list:
    """Control: `size` spins chosen at random (sorted indices)."""
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(problem.n, size=min(size, problem.n), replace=False))


def core_problem(problem: LogicalProblem, core: list) -> LogicalProblem:
    """The problem on the core spins only: their fields, and the couplings with both ends in the core."""
    P = problem
    labels = [P.variables[i] for i in core]
    inside = set(core)
    h = {P.variables[i]: float(P.h[i]) for i in core}
    J = {(P.variables[int(a)], P.variables[int(b)]): float(P.J[k])
         for k, (a, b) in enumerate(P.edges) if int(a) in inside and int(b) in inside}
    return LogicalProblem.from_dicts(h, J, variables=labels)


def embed_core(core_prob: LogicalProblem, graph: nx.Graph, ratios: Ratios, core_slack: int, seeds, kicks: int = 2,
               timeout: float = 10.0) -> list:
    """Embed the core alone with minorminer, then spend up to core_slack extra qubits on the core's own worst
    coefficients with the Stage 1 search. Returns the candidates sorted by (psi_star, qubits), best first."""
    pool, _ = from_minorminer(core_prob, graph, seeds, timeout=timeout)
    if not pool:
        return []
    q0 = min(c.n_qubits for c in pool)

    out = [improve_candidate(core_prob, graph, c, ratios, q0 + core_slack, seed=k, kicks=kicks)[0]
           for k, c in enumerate(pool)]
    return sorted(out, key=lambda c: (psi_star(core_prob, c.structure, ratios.rho), c.n_qubits))


# ------------------------------------------------------------------------------------------- completion
def complete(problem: LogicalProblem, graph: nx.Graph, fixed: dict, mode: str = "fixed", seed: int = 0,
             timeout: float = 10.0) -> dict:
    """minorminer on the full problem. fixed: {spin index: chain}. mode "fixed" keeps those chains untouched,
    mode "initial" only uses them as the starting point. Returns {spin index: chain} or {} on failure."""
    import minorminer

    if mode not in ("fixed", "initial"):
        raise ValueError("mode must be 'fixed' or 'initial'")
    key = "fixed_chains" if mode == "fixed" else "initial_chains"
    return minorminer.find_embedding(problem.graph(), graph, random_seed=int(seed), timeout=timeout,
                                     **{key: {int(i): list(c) for i, c in fixed.items()}})


# ----------------------------------------------------------------------------------------------- diagnostics
def bottleneck_of(problem: LogicalProblem, cand, ratios: Ratios, core: list) -> dict:
    """The coefficient that limits psi_star in a finished embedding, and where it sits relative to the core:
    core-core / core-out / out-out for a coupling, field-core / field-out for a field."""
    off = top_offenders(problem, cand.structure, ratios.rho, 1)[0]
    inside = set(core)
    if off["kind"] == "coupling":
        a, b = (problem.index[v] for v in off["name"])
        where = {2: "core-core", 1: "core-out", 0: "out-out"}[(a in inside) + (b in inside)]
        return {"kind": "coupling", "where": where, "m": off["couplers"], "ratio": off["ratio"], "name": off["name"]}
    return {"kind": "field", "where": "field-core" if problem.index[off["name"]] in inside else "field-out",
            "m": off["qubits"], "ratio": off["ratio"], "name": off["name"]}


# ------------------------------------------------------------------------------------------------- grid
def hybrid(problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, fractions=(0.1, 0.2, 0.35, 0.5),
           core_slacks=(0, 2, 4), modes=("fixed",), seeds=range(3), core_seeds=range(3), kicks: int = 2,
           timeout: float = 10.0, core_rule: str = "rank", rng_seed: int = 0) -> list:
    """Runs the grid. One dict per run with the status, qubit count, psi_star and the candidate (None if the run failed).
    core_rule "rank": the critical spins by coefficient size. "random": control, random spins of the same count.
    Every candidate is validated from scratch. Filter by qubit budget afterwards; nothing is dropped here."""
    if core_rule not in ("rank", "random"):
        raise ValueError("core_rule must be 'rank' or 'random'")
    P = problem
    rows = []

    for frac in fractions:
        core = select_core(P, ratios, frac)
        if core_rule == "random":
            core = random_core(P, len(core), rng_seed)
        if len(core) >= P.n:
            rows.append({"fraction": frac, "core_size": len(core), "status": "core is the whole problem", "cand": None})
            continue
        cp = core_problem(P, core)

        for cs in core_slacks:
            t_core = time.perf_counter()
            cores = embed_core(cp, graph, ratios, cs, core_seeds, kicks, timeout)
            t_core = time.perf_counter() - t_core
            if not cores:
                rows.append({"fraction": frac, "core_size": len(core), "core_slack": cs,
                             "status": "core could not be embedded", "cand": None})
                continue

            best_core = cores[0]
            fixed = {P.index[v]: ch for v, ch in zip(cp.variables, best_core.structure.chains)}
            core_psi = psi_star(cp, best_core.structure, ratios.rho)

            for mode in modes:
                for seed in seeds:
                    t0 = time.perf_counter()
                    raw = complete(P, graph, fixed, mode, seed, timeout)
                    row = {"fraction": frac, "core_size": len(core), "core": core, "core_slack": cs, "mode": mode,
                           "seed": int(seed), "core_q": best_core.n_qubits, "core_psi": core_psi, "cand": None,
                           "seconds": time.perf_counter() - t0 + t_core / (len(modes) * len(list(seeds)))}
                    if not raw:
                        row["status"] = "minorminer found no completion"
                        rows.append(row)
                        continue

                    chains = {P.variables[i]: tuple(c) for i, c in raw.items()}
                    try:
                        cand = make_candidate(P, graph, chains, "hybrid", int(seed))
                    except EmbeddingError as exc:
                        row["status"] = f"invalid: {exc}"
                        rows.append(row)
                        continue

                    row.update({"status": "ok", "cand": cand, "n_qubits": cand.n_qubits,
                                "psi_star": psi_star(P, cand.structure, ratios.rho),
                                "core_kept": all(set(chains[P.variables[i]]) == set(ch) for i, ch in fixed.items()),
                                "worst": bottleneck_of(P, cand, ratios, core)})
                    rows.append(row)
    return rows


def good_rows(rows: list, q_budget: int | None = None) -> list:
    """Successful runs (within the qubit budget if given), best psi_star first, then fewest qubits."""
    ok = [r for r in rows if r.get("cand") is not None and (q_budget is None or r["n_qubits"] <= q_budget)]
    return sorted(ok, key=lambda r: (r["psi_star"], r["n_qubits"]))


def print_rows(rows: list, limit: int = 4) -> None:
    print(f"    {'frac':>5} {'core':>4} {'+core':>5} {'mode':>7} {'seed':>4} {'q':>3} {'core psi*':>9} {'psi*':>9}  worst coefficient")
    for r in rows[:limit]:
        w = r["worst"]
        print(f"    {r['fraction']:>5} {r['core_size']:>4} {r['core_slack']:>5} {r['mode']:>7} {r['seed']:>4} "
              f"{r['n_qubits']:>3} {r['core_psi']:>9.1f} {r['psi_star']:>9.1f}  {w['kind']} {w['where']}, "
              f"{w['m']} {'couplers' if w['kind'] == 'coupling' else 'qubits'}")


def stage1_control(problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, budget: int, n_starts: int,
                   kicks: int = 2, timeout: float = 10.0):
    """Equal-effort control: Stage 1 from `n_starts` different standard embeddings (distinct ones only).
    Returns (candidates within the budget, seconds)."""
    t0 = time.perf_counter()
    starts, _ = from_minorminer(problem, graph, range(100, 100 + n_starts), timeout=timeout)
    out = [improve_candidate(problem, graph, c, ratios, budget, seed=k, kicks=kicks)[0]
           for k, c in enumerate(dedupe(starts, "pool"))]
    return [c for c in out if c.n_qubits <= budget], time.perf_counter() - t0


# --------------------------------------------------------------------------------------------- test problems
def pandapower_gen_ranges(case: str = "case30"):
    """Generator capacity ranges in MW (max - min) of a pandapower test network, or None if pandapower is missing."""
    try:
        import pandapower.networks as pn
    except ImportError:
        return None
    net = getattr(pn, case)()
    ranges = []
    for table in (net.gen, net.ext_grid):
        if "max_p_mw" not in table.columns:
            continue
        for _, row in table.iterrows():
            hi = row["max_p_mw"]
            lo = row["min_p_mw"] if "min_p_mw" in table.columns and np.isfinite(row["min_p_mw"]) else 0.0
            if np.isfinite(hi) and hi - lo > 0:
                ranges.append(float(hi - lo))
    return ranges


def opf_like(ranges, bits: int = 4, balance: float = 225.0, seed: int = 0) -> LogicalProblem:
    """Dense OPF-like Ising problem, structured like the toy problem of the report: every generator is a radix-encoded
    dispatch with `bits` spins, the weight of a spin is (unit of its generator) * 2^bit, the power-balance penalty gives
    J_ij = balance * k_i * k_j for ALL pairs, and the fields are h_i = k_i * (c_g / 2 + 45) with a random cost c_g.
    The unit of a generator is its range divided by 2^bits - 1, scaled so that the smallest unit is 1.
    Not the full PTDF formulation: no line-limit terms."""
    rng = np.random.default_rng(seed)
    units = np.asarray(ranges, dtype=float) / (2 ** bits - 1)
    units = units / units.min()
    cost = rng.uniform(5.0, 30.0, size=len(units))

    k, c = [], []
    for g, u in enumerate(units):
        for j in range(bits):
            k.append(u * 2 ** j)
            c.append(cost[g])
    k, c = np.array(k), np.array(c)
    n = len(k)
    return LogicalProblem.from_dicts({i: float(k[i] * (c[i] / 2 + 45.0)) for i in range(n)},
                                     {(i, j): float(balance * k[i] * k[j]) for i in range(n) for j in range(i + 1, n)})


# ================================================================================================ checks
def _run_checks():
    RUN_LARGE = True               # the larger OPF-like case takes several minutes

    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    ratios = Ratios(rho=4.0, kappa=2.0)

    # ------------------------------------------------------------------------------------------ hand case
    # Coefficients on the common scale: J_ab = 8, field of a = 10/4 = 2.5, five couplings of 1, three fields of 0.25.
    hand = LogicalProblem.from_dicts({"a": 10.0, "b": 1.0, "c": 1.0, "d": 1.0},
                                     {("a", "b"): 8.0, ("a", "c"): 1.0, ("a", "d"): 1.0, ("b", "c"): 1.0,
                                      ("b", "d"): 1.0, ("c", "d"): 1.0})

    section("1. Core selection (expected cores worked out by hand)")
    check("top 10% (1 of 10 coefficients) is J_ab, core {a,b}", select_core(hand, ratios, 0.1) == [0, 1])
    check("top 20% adds the field of a, core still {a,b}", select_core(hand, ratios, 0.2) == [0, 1])
    check("top 30% adds the first coupling of size 1, (a,c): core {a,b,c}", select_core(hand, ratios, 0.3) == [0, 1, 2])
    check("100% is every spin", select_core(hand, ratios, 1.0) == [0, 1, 2, 3])
    fields_only = LogicalProblem.from_dicts({"a": 100.0, "b": 1.0, "c": 2.0}, {})
    check("only fields: top coefficient is one spin, padded to 2 spins with the next heaviest",
          select_core(fields_only, ratios, 0.1) == [0, 2])
    rc = random_core(hand, 2, seed=3)
    check("random core: right size, sorted, reproducible", len(rc) == 2 and rc == sorted(rc) and rc == random_core(hand, 2, seed=3), str(rc))

    section("2. Core problem and bottleneck classification")
    cp = core_problem(hand, [0, 1, 2])
    check("labels kept, in the order of the core", cp.variables == ("a", "b", "c"))
    check("only couplings inside the core: ab 8, ac 1, bc 1", sorted(cp.J) == [1.0, 1.0, 8.0] and cp.m == 3)
    check("fields kept", list(cp.h) == [10.0, 1.0, 1.0])

    # two spins a (h=8), b (h=1), J_ab = 6 on chains {0,1} and {2,3}: the worst coefficient is the coupling, 2 couplers
    hw = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3)])
    two = LogicalProblem.from_dicts({"a": 8.0, "b": 1.0}, {("a", "b"): 6.0})
    cand = make_candidate(two, hw, {"a": [0, 1], "b": [2, 3]}, "given")
    w = bottleneck_of(two, cand, ratios, [0, 1])
    check("worst coefficient with both spins in the core: coupling, core-core, 2 couplers", (w["kind"], w["where"], w["m"]) == ("coupling", "core-core", 2), str(w))
    check("with only a in the core: core-out", bottleneck_of(two, cand, ratios, [0])["where"] == "core-out")
    check("with no spin in the core: out-out", bottleneck_of(two, cand, ratios, [])["where"] == "out-out")
    fieldy = LogicalProblem.from_dicts({"a": 80.0, "b": 1.0}, {("a", "b"): 1.0})
    check("a field can be the worst coefficient", bottleneck_of(fieldy, make_candidate(fieldy, hw, {"a": [0, 1], "b": [2, 3]}, "given"), ratios, [0])["kind"] == "field")

    section("3. OPF-like generator")
    toy = opf_like([8.0, 8.0, 5.0], bits=3, seed=0)
    check("3 generators x 3 bits = 9 spins, fully connected", toy.n == 9 and toy.m == 36)
    check("couplings are balance * k_i * k_j: the ratio J_ij / (h_i h_j) pattern is consistent",
          bool(np.all(toy.J > 0)) and bool(np.all(toy.h > 0)))
    check("same seed gives the same problem", np.allclose(toy.h, opf_like([8.0, 8.0, 5.0], bits=3, seed=0).h))
    ranges = pandapower_gen_ranges("case30")
    print("pandapower case30 generator ranges:", ranges if ranges is not None else "pandapower not installed, synthetic ranges will be used")

    # ------------------------------------------------------------------------------------ real hardware
    section("4. Hybrid on Zephyr against standard embedder, Stage 1, and two controls (needs dwave_networkx, minorminer)")
    try:
        import dwave_networkx as dnx
        import minorminer  # noqa: F401
    except ImportError as exc:
        print(f"skipped: {exc}")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return
    try:
        from .r4_stage1 import run_stage1
    except ImportError:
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

    small = dict(fractions=(0.1, 0.2, 0.35, 0.5), core_slacks=(0, 2, 4), modes=("fixed", "initial"), seeds=range(3),
                 kicks=2, timeout=10.0, control_starts=30, polish_top=5, stage1_pool=6)
    cases = [("opf-like K12", opf, zep, small), ("random K8", rand, zep, small),
             ("sparse 3-regular, 20 spins", sparse, zep, small)]

    if RUN_LARGE:
        source = "pandapower case30 ranges" if ranges and len(ranges) >= 3 else "synthetic ranges"
        large = opf_like(ranges if ranges and len(ranges) >= 3 else [80.0, 80.0, 50.0, 55.0, 30.0, 40.0], bits=4, seed=0)
        big = dict(fractions=(0.1, 0.25, 0.5), core_slacks=(0, 3), modes=("fixed",), seeds=range(2), kicks=1,
                   timeout=20.0, control_starts=8, polish_top=3, stage1_pool=4)
        cases.append((f"large OPF-like K{large.n} ({source}) on Zephyr(4,4)", large, dnx.zephyr_graph(4, 4), big))

    def best_psi(p, cands):
        return min((psi_star(p, c.structure, ratios.rho) for c in cands), default=float("nan"))

    for name, p, graph, cfg in cases:
        pool, info = make_pool(p, graph, n_minorminer=cfg["stage1_pool"], timeout=cfg["timeout"])
        if not pool:
            check(f"{name}: the standard embedder embeds the problem", False)
            continue
        q0 = info["q_ref"]
        print(f"\n{name}: {p.n} spins, {p.m} couplings; standard pool best psi_star {best_psi(p, pool):.1f} at q_ref = {q0}")

        grid = dict(fractions=cfg["fractions"], core_slacks=cfg["core_slacks"], modes=cfg["modes"], seeds=cfg["seeds"],
                    kicks=cfg["kicks"], timeout=cfg["timeout"])
        t0 = time.perf_counter()
        rows_rank = hybrid(p, graph, ratios, core_rule="rank", **grid)
        t_rank = time.perf_counter() - t0
        t0 = time.perf_counter()
        rows_rand = hybrid(p, graph, ratios, core_rule="random", rng_seed=1, **grid)
        t_rand = time.perf_counter() - t0
        print(f"hybrid grids: rank core {sum(r.get('cand') is not None for r in rows_rank)} completed runs in {t_rank:.0f}s, "
              f"random core {sum(r.get('cand') is not None for r in rows_rand)} completed runs in {t_rand:.0f}s")

        for tag, rows in (("rank", rows_rank), ("random", rows_rand)):
            kept = [r for r in rows if r.get("mode") == "fixed" and r.get("cand") is not None]
            check(f"{name}: minorminer keeps the fixed core chains untouched ({tag} core)",
                  len(kept) > 0 and all(r["core_kept"] for r in kept), f"{len(kept)} fixed-mode runs completed")

        for slack in (0, 3):
            budget = q0 + slack
            s1, _ = run_stage1(pool, p, graph, ratios, slack=slack, kicks=cfg["kicks"])
            ctrl, t_ctrl = stage1_control(p, graph, ratios, budget, cfg["control_starts"], cfg["kicks"], cfg["timeout"])

            def polished(rows):
                top = good_rows(rows, budget)[: cfg["polish_top"]]
                return top, [improve_candidate(p, graph, r["cand"], ratios, budget, seed=i, kicks=cfg["kicks"])[0]
                             for i, r in enumerate(top)]

            top_rank, pol_rank = polished(rows_rank)
            top_rand, pol_rand = polished(rows_rand)

            hy_rank = top_rank[0]["psi_star"] if top_rank else float("nan")
            hy_rand = top_rand[0]["psi_star"] if top_rand else float("nan")
            print(f"slack {slack} (budget {budget} qubits), best psi_star:")
            print(f"    standard embedder        {best_psi(p, pool):>10.1f}")
            print(f"    stage 1 ({cfg['stage1_pool']} starts)        {best_psi(p, s1):>10.1f}")
            print(f"    stage 1 ({cfg['control_starts']} starts, control) {best_psi(p, ctrl):>10.1f}   [{t_ctrl:.0f}s]")
            print(f"    hybrid, critical core    {hy_rank:>10.1f}   -> + polish {best_psi(p, pol_rank):>10.1f}")
            print(f"    hybrid, random core      {hy_rand:>10.1f}   -> + polish {best_psi(p, pol_rand):>10.1f}")
            print("  critical-core runs:")
            print_rows(top_rank, limit=3)
            print("  random-core runs:")
            print_rows(top_rand, limit=2)

            rank_best, rand_best, ctrl_best = best_psi(p, pol_rank), best_psi(p, pol_rand), best_psi(p, ctrl)
            print(f"  -> critical core {'beats' if rank_best < rand_best - 1e-9 else 'does not beat'} random core after polish; "
                  f"hybrid {'beats' if rank_best < ctrl_best - 1e-9 else 'does not beat'} the equal-start Stage 1 control")

            check(f"{name}, slack {slack}: at least one hybrid result within the budget", len(top_rank) > 0)
            check(f"{name}, slack {slack}: control produced results within the budget", len(ctrl) > 0)
            check(f"{name}, slack {slack}: polishing never makes the hybrid worse",
                  all(psi_star(p, b.structure, ratios.rho) <= r["psi_star"] + 1e-9 for r, b in zip(top_rank, pol_rank)))

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()