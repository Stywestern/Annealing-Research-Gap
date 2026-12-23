"""Diverse R2 calibration. Edit the execution settings at the bottom.

plan builds layouts, pilot times a smaller independent study, full resumes the
main experiment, report reanalyses completed full panels without sampling.
"""
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

if __name__ in ("__main__", "__mp_main__") and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "solvers.range_embedding.experiments"

if __name__ in ("__main__", "__mp_main__"):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import dimod
import networkx as nx
import numpy as np
import pandas as pd

from solvers.simulated_quantum_annealing import EmulatedQPU, Hardware, SAFreezeout, Schedule
from solvers.simulated_quantum_annealing.s2_embedding import chain_strengths, find_embeddings
from .analyze_embedding_candidates import shortlist, table
from .generate_embedding_candidates import programming, score_tie
from ..r1_model import PhysicalModel
from ..r2_objectives import R2, WeightedTerms
from ..r5_evaluation import compare_objective


ROOT = Path(__file__).resolve().parents[1] / "out" / "calibration_diverse_v1"
SIZES = dict(dispatch=(9, 30, 78), independent=(16, 64, 256), frustrated=(16, 64, 256),
             planted=(32, 256, 1024), maxcut=(16, 64, 256), partition=(12, 36, 78),
             hardware=(128, 512, 2048), opf=(20, 10, 5))  # OPF sizes are MW steps
TERMS = list(WeightedTerms._fields)
# Paired controls share a base instance, layout, allocation seeds and sampler seeds.
# Each row changes one factor from the 12-bit nominal condition.
CONDITIONS = [(12, 0., 1.), (8, 0., 1.), (16, 0., 1.), (0, 0., 1.),
              (12, .003, 1.), (12, .01, 1.), (12, 0., .75), (12, 0., 1.25), (12, 0., 1.5)]
READS, SWEEPS, SEEDS = 100, 1000, 3
MAX_CHAIN = 12
DRAWS = 5
REPLICATES = 4


@lru_cache(maxsize=1)
def hardware():
    return Hardware.ideal_zephyr(m=12)


def native(n, rng):
    """Contract disjoint hardware edges, then take a connected n-vertex patch."""
    graph = hardware().graph
    pairs = sorted(tuple(sorted(e)) for e in nx.maximal_matching(graph))
    if len(pairs) < n:
        # Zephyr's integer numbering groups the two qubit orientations.
        left = set(range(len(graph)//2))
        cross = nx.Graph((u, v) for u, v in graph.edges if (u in left) != (v in left))
        matching = nx.bipartite.maximum_matching(cross, top_nodes=left)
        pairs = sorted((u, matching[u]) for u in left if u in matching)
    owner = {q: i for i, edge in enumerate(pairs) for q in edge}
    g = nx.Graph((owner[u], owner[v]) for u, v in graph.edges
                 if u in owner and v in owner and owner[u] != owner[v])
    component = sorted(max(nx.connected_components(g), key=len))
    order = list(nx.bfs_tree(g, int(rng.choice(component))))[:n]
    if len(order) != n:
        raise ValueError(f"Only {len(order)} connected pairs available for {n} spins")
    mapping = {i: list(pairs[v]) for i, v in enumerate(order)}
    return nx.relabel_nodes(g.subgraph(order), {v: i for i, v in enumerate(order)}), mapping


def instance(family, size, seed, variant):
    """Return a spin BQM, certified optimum if available, decoder data and native minor."""
    rng = np.random.default_rng(seed)
    n = SIZES[family][size]
    mapping = None
    meta = {}
    ratio = (10, 100, 1000, 10000, 100000)[seed % 5] if variant else 1
    penalty = (1.1, 1.5, 2., 5., 10.)[seed % 5] if variant else 1.05

    if family == "opf":
        import pandapower.networks as pn
        from solvers.qubo_formulator import QuboFormulator
        net = pn.case5()
        net.load.loc[:, "p_mw"] *= (1., .96, 1.04, .98)[seed % 4]
        model = QuboFormulator(mw_precision=n, encoding="bounded" if variant else "radix").formulate(net)
        return model.bqm.spin, None, dict(model=model), None

    if family == "dispatch":
        # Each generator can produce 0..7 units. Merit order is exact for linear costs.
        power = np.tile([1, 2, 4], n // 3)
        demand = int(rng.integers(n, 2*n))
        price = np.repeat(rng.permutation(np.arange(10, 10 + n//3)), 3)
        cost = power * price
        optimum = np.sort(np.repeat(price[::3], 7))[:demand].sum()
        bqm = dimod.BinaryQuadraticModel(dict(enumerate(cost.astype(float))), {}, 0., dimod.BINARY)
        bqm.add_linear_equality_constraint(list(enumerate(power)), penalty * max(price), -demand)
        meta = dict(power=power, demand=demand, cost=cost)

    elif family == "independent":
        # One maximum-weight vertex per clique, with no conflicts among those maxima.
        groups = np.arange(n).reshape(-1, 4)
        weights = rng.integers(1, 20, n)
        weights[::4] = rng.integers(20, 40, len(groups))
        edges = [tuple(map(int, e)) for group in groups for e in combinations(group, 2)]
        for i in range(len(groups)):
            for j in range(1, 2 + seed % 3):
                edges.append((4*i + int(rng.integers(1, 4)), 4*((i+j) % len(groups))))
        bqm = dimod.BinaryQuadraticModel(dict(enumerate(-weights.astype(float))),
                                         dict.fromkeys(edges, penalty * max(weights)), 0., dimod.BINARY)
        optimum = -weights[::4].sum()
        meta = dict(edges=np.array(edges), cost=-weights)

    elif family == "partition":
        # Each triple a,b,a+b has a zero-residue witness.
        a = rng.integers(1, 100, (n//3, 2))
        a[:, 0] *= ratio
        numbers = np.column_stack((a, a.sum(axis=1))).ravel()
        meta = dict(numbers=numbers)
        w = numbers / numbers.max()
        bqm = dimod.BinaryQuadraticModel({i: 0. for i in range(n)},
            {(i, j): 2*w[i]*w[j] for i, j in combinations(range(n), 2)}, w @ w, dimod.SPIN)
        optimum = 0.

    else:
        # Every edge or frustrated triangle attains its lower bound at the witness.
        if family in ("hardware", "planted"):
            graph, mapping = native(n, rng)
            if family == "planted":
                tree = nx.bfs_tree(graph, 0).to_undirected()
                tree.add_edges_from(e for e in graph.edges if rng.random() < .15)
                graph = tree
        else:
            graph = nx.watts_strogatz_graph(n, 4 + 2*(seed % 3), .15, seed=seed)
        witness = rng.choice([-1, 1], n)
        bqm = dimod.BinaryQuadraticModel(dict.fromkeys(range(n), 0.), {}, 0., dimod.SPIN)
        optimum = 0.
        for u, v in sorted(graph.edges):
            w = 1.01 * ratio ** rng.uniform(-1, 0)
            if family == "maxcut" and witness[u] == witness[v]:
                continue
            bqm.add_quadratic(u, v, -w * witness[u] * witness[v])
            optimum -= w
        if family in ("frustrated", "maxcut"):
            for i in range(n):
                u, v, z = i, (i+1) % n, (i+2) % n
                w = ratio ** rng.uniform(-1, 0)
                if family == "maxcut":
                    if witness[u] == witness[v] == witness[z]:
                        continue
                    for a, b in combinations((u, v, z), 2):
                        bqm.add_quadratic(a, b, w)
                else:
                    for a, b, sign in ((u, v, -1), (v, z, -1), (u, z, 1)):
                        bqm.add_quadratic(a, b, sign * w * witness[a] * witness[b])
                optimum -= w
        if family in ("hardware", "planted"):
            for v in range(n):
                w = .2 * ratio ** rng.uniform(-1, 0)
                bqm.set_linear(v, -w * witness[v])
                optimum -= w
        if not np.isclose(bqm.energy(dict(enumerate(witness))), optimum):
            raise ValueError("Invalid planted certificate")
    return bqm.spin, float(optimum), meta, mapping


# Layouts are frozen before observing any sampler output.
def grow(base, additions, concentrated, cap):
    graph = hardware().graph
    chains = {v: list(chain) for v, chain in base.items()}
    used = {q for chain in chains.values() for q in chain}
    for _ in range(additions):
        for chain in sorted(chains.values(), key=len, reverse=concentrated):
            if len(chain) >= cap:
                continue
            free = {r for q in chain for r in graph[q]} - used
            if free:
                q = min(free)
                used.add(q)
                chain.append(q)
                break
        else:
            break
    return chains


def layouts(bqm, mapping, seed):
    if mapping is None:
        found = find_embeddings(bqm, hardware(), methods=("clique", "minorminer"),
                                seeds=range(seed, seed+3), timeout=6., verbose=False)
        options = [r["embedding"] for r in found.values()
                   if max(map(len, r["embedding"].values())) <= MAX_CHAIN]
        options.sort(key=lambda m: sum(map(len, m.values())))
    else:
        options = [mapping]
    if not options:
        return {}
    base = options[0]
    result = {"base": base}
    if len(options) > 1:
        result["alternate"] = options[-1]
    cap = min(MAX_CHAIN, max(max(map(len, base.values())) + 1, (4, 6, 8, 10)[seed % 4]))
    extra = max(4, min(64, len(base)//3))
    for name, concentrated in (("spread", False), ("long", True)):
        result[name] = grow(base, extra, concentrated, cap)
    # Avoid giving duplicate mappings extra votes.
    seen, distinct = set(), {}
    for name, m in result.items():
        signature = tuple(tuple(sorted(m[v])) for v in bqm.variables)
        if signature not in seen:
            distinct[name] = [list(map(int, chain)) for chain in signature]
            seen.add(signature)
    return distinct


def atomic(path, text):
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf8")
    temp.replace(path)


def prepare(job):
    family, size, rep, variant = job
    seed = 7500 + 101*size + rep
    key = f"{family}_{size}_{rep}_{variant}"
    path = ROOT / "layouts" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    bqm, _, _, mapping = instance(family, size, seed, variant)
    # Match the two coefficient variants on the exact same chains.
    if variant and family != "opf":
        maps = prepare((family, size, rep, 0))["maps"]
    else:
        maps = layouts(bqm, mapping, seed)
    for chains in maps.values():
        PhysicalModel(bqm, hardware(), dict(zip(bqm.variables, chains)))
    coeff = np.abs([*bqm.linear.values(), *bqm.quadratic.values()])
    record = dict(key=key, family=family, size=size, rep=rep, variant=variant, seed=seed,
                  logical=len(bqm.variables), interactions=bqm.num_interactions,
                  dynamic_range=float(coeff.max()/coeff[coeff > 0].min()), maps=maps)
    atomic(path, json.dumps(record))
    return record


def allocations(model, seed, multiplier):
    strength = chain_strengths(model.logical, model.embedding).uniform * multiplier
    yield "ocean", model.ocean(chain_strength=strength)
    for rule in ("level", "concentrated"):
        yield rule, model.allocate(fields=rule, couplers=rule, chain_strength=strength)
    for i in range(DRAWS):
        yield f"draw{i}", model.allocate(fields="random", couplers="random",
                                        chain_strength=strength, seed=[seed, i])


def outcomes(samples, bqm, optimum, meta):
    # Work in the original logical units after majority vote, before descent.
    spins = samples.record.sample[:, [samples.variables.index(v) for v in bqm.variables]]
    energy = bqm.energies((spins, list(bqm.variables)))
    broken = samples.record.chain_break_fraction
    out = dict(mean_energy=energy.mean(), tail_energy=np.sort(energy)[:max(1, len(energy)//10)].mean(),
               best_energy=energy.min(), intact_pct=100*np.mean(broken == 0),
               broken_pct=100*broken.mean())
    if optimum is not None:
        if energy.min() < optimum - 1e-7:
            raise ValueError("Read below certified optimum")
        out["ground_pct"] = 100*np.mean(energy <= optimum + 1e-7)
    if "numbers" in meta:
        # The smallest nonzero squared residue can fall below floating point tolerance.
        numbers = meta["numbers"][list(bqm.variables)]
        out["ground_pct"] = 100*np.mean(spins @ numbers == 0)
    elif meta:
        x = ((spins.astype(int) + 1)//2)
        if "model" in meta:
            decoded = [meta["model"].decode(dict(zip(bqm.variables, row)), tolerance_mw=1e-6,
                                            rebalance_slack=False)["raw"] for row in x]
            valid = np.array([d["feasible"] for d in decoded], dtype=bool)
            cost = np.array([d["cost"] for d in decoded])
        else:
            # Generator / vertex labels are integers even if dimod reordered them.
            x = x[:, [bqm.variables.index(i) for i in range(len(bqm.variables))]]
            cost = x @ meta["cost"]
            if "edges" in meta:
                u, v = meta["edges"].T
                valid = ~(x[:, u] * x[:, v]).any(axis=1)
            else:
                valid = (x @ meta["power"] == meta["demand"])
            out["good10_pct"] = 100*np.mean(valid & (cost <= optimum + .1*abs(optimum)))
        out["feasible_pct"] = 100*valid.mean()
        out["best_feasible_cost"] = cost[valid].min() if valid.any() else np.nan
    return out


def sample_panel(job):
    key, condition, pilot = job
    folder = ROOT / ("pilot" if pilot else "full")
    path = folder / f"{key}_{condition}.csv"
    if path.exists():
        return
    start = perf_counter()
    record = json.loads((ROOT / "layouts" / f"{key}.json").read_text())
    maps = record.pop("maps")
    seed = record["seed"]
    bqm, optimum, meta, _ = instance(record["family"], record["size"], seed, record["variant"])
    bits, noise, factor = CONDITIONS[condition]
    hw = hardware()
    config = replace(programming(hw, bits), ice_sigma_h=noise, ice_sigma_j=noise)
    objective = R2(bqm, hw, config, max_chain_length=MAX_CHAIN)
    sampler = SAFreezeout(hw, Schedule.from_csv(), freeze_s=.6, num_sweeps=SWEEPS)
    device = EmulatedQPU(hw, config, sampler)
    span = 2*sum(map(abs, [*bqm.linear.values(), *bqm.quadratic.values()]))
    rows = []
    for layout, chains in maps.items():
        model = PhysicalModel(bqm, hw, dict(zip(bqm.variables, chains)))
        unique = {}
        for rule, problem in allocations(model, seed, factor):
            if pilot and rule not in ("ocean", "draw0"):
                continue
            ar = problem.ideal
            signature = tuple(a.tobytes() for a in (ar.h, ar.rows, ar.cols, ar.J))
            if signature in unique:
                continue
            unique[signature] = rule
            terms = objective.measure(problem)
            costs = {key: getattr(terms, key) for key in TERMS}
            costs["R2"] = objective.loss(terms)
            for j in range(1 if pilot else SEEDS):
                trial = seed*100 + j
                run = device.sample(problem, seed=trial, num_reads=READS, reads_per_programming=READS,
                                    output_vartype=dimod.SPIN, postprocess="raw",
                                    chain_break_method="majority", include_provenance=False)
                samples = run.raw_sampleset
                if len(samples) != READS or not np.all(samples.record.num_occurrences == 1):
                    raise ValueError("Expected unaggregated raw reads")
                metrics = outcomes(samples, bqm, optimum, meta)
                rows.append(dict(**record, condition=condition, bits=bits, noise=noise, strength=factor,
                                 layout=layout, rule=rule, trial=trial, qubits=len(ar.h),
                                 longest=max(map(len, chains)), optimum=optimum, span=span,
                                 scale=1/terms.inverse_scale, **costs, **metrics))
    frame = pd.DataFrame(rows)
    frame["panel_seconds"] = perf_counter() - start
    atomic(path, frame.to_csv(index=False))


def set_output(folder):
    global ROOT
    ROOT = folder


def run_jobs(fn, jobs, workers):
    if not jobs:
        return []
    if workers == 1:
        return [fn(job) for job in jobs]
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=set_output, initargs=(ROOT,)) as pool:
        pending = {pool.submit(fn, job): job for job in jobs}
        for i, future in enumerate(as_completed(pending), 1):
            try:
                results.append(future.result())
            except Exception as exc:
                for task in pending:
                    task.cancel()
                raise RuntimeError(f"Failed {fn.__name__} for {pending[future]}") from exc
            if i == 1 or i % 10 == 0 or i == len(jobs):
                print(f"{fn.__name__} {i}/{len(jobs)}", flush=True)
    return results


def make_plan(workers):
    jobs = [(family, size, rep) for family in SIZES for size in range(3) for rep in range(REPLICATES)]
    records = []
    for variant in (0, 1):
        records.extend(run_jobs(prepare, [(*job, variant) for job in jobs], workers))
    rows = []
    for record in sorted(records, key=lambda r: r["key"]):
        info = record.copy()
        maps = info.pop("maps")
        for layout, chains in (maps or {"unavailable": []}).items():
            lengths = np.array(list(map(len, chains)), dtype=int)
            rows.append(dict(**info, layout=layout, qubits=lengths.sum(), longest=max(lengths, default=0),
                             length_penalty=np.mean((lengths-1)**2) if chains else np.nan))
    plan = pd.DataFrame(rows)
    atomic(ROOT / "plan.csv", plan.to_csv(index=False))
    return plan


def schedule(plan, pilot):
    jobs = []
    for r in plan.drop_duplicates("key").itertuples():
        if not r.qubits:
            continue
        if pilot:
            if r.rep == 0 and r.variant == 0:
                jobs.append((r.key, 0, True))
            continue
        # Rotate the paired stress tests across replicas. Both variants see identical settings.
        start = 2*((r.rep + r.size + list(SIZES).index(r.family)) % 4)
        jobs.extend((r.key, k, False) for k in (0, start+1, start+2))
    return jobs


def estimate(plan, pilot, workers):
    # Measured worker time per layout at each size, scaled to the full recipe count.
    costs = []
    for (family, size), group in plan[plan.qubits > 0].groupby(["family", "size"]):
        rows = pilot[(pilot.family == family) & (pilot["size"] == size)]
        seconds = rows.panel_seconds.iloc[0]/len(rows) if len(rows) else np.nan
        hours = seconds * len(group) * 3 * SEEDS * (DRAWS+3) / 3600
        costs.append(dict(family=family, size=size, layouts=len(group), worker_hours=hours))
    frame = pd.DataFrame(costs)
    frame.to_csv(ROOT / "estimate.csv", index=False)
    print(f"Approximate full sampling hours at {workers} workers: {frame.worker_hours.sum()/workers:.2f}")
    print("Assumes linear speedup and no duplicate full allocations.",
          "Unestimated groups:", int(frame.worker_hours.isna().sum()))


# Each panel contains every allocation on a layout, or every layout together.
# Evaluate selection by decoded energy even if all ground-state hit rates are zero.
METRICS = ["mean_energy", "tail_energy", "ground_pct", "intact_pct", "broken_pct",
           "feasible_pct", "good10_pct", "best_feasible_cost"]


def panels(means, scope):
    keys = ["key", "condition"] + (["layout"] if scope == "within" else [])
    for _, group in means.groupby(keys, sort=False):
        reference = group.rule.eq("ocean")
        if scope == "across":
            reference &= group.layout.eq("base")
        group = pd.concat([group[reference], group[~reference]])
        if len(group) < 2:
            continue
        x = group[TERMS].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite R2 term in {group.key.iloc[0]}")
        y = group.mean_energy.to_numpy()
        # Midrank utility assigns tied energies the same credit, including flat panels.
        utility = (len(y) - group.mean_energy.rank().to_numpy()) / (len(y)-1)
        yield group, x, utility


def fit(train, dimensions, floor=False):
    """Maximize mean selected energy percentile, weighting base instances equally."""
    norm = np.quantile(np.vstack([x for _, x, _ in train]), .9, axis=0)
    norm[norm <= 0] = 1.
    grid = np.array([np.diff((0, *cuts, 10+dimensions)) - 1
                     for cuts in combinations(range(1, 10+dimensions), dimensions-1)]) / 10
    if floor:
        grid = grid[grid.min(axis=1) >= .1]
    grid = np.pad(grid, ((0, 0), (0, 5-dimensions)))
    gains = {}
    for group, x, utility in train:
        loss = np.einsum("ij,kj->ik", grid/norm, x)
        wins = score_tie(loss, loss.min(axis=1, keepdims=True))
        quality = (wins * utility).sum(axis=1) / wins.sum(axis=1)
        gains.setdefault(group.key.iloc[0], []).append(quality)
    score = np.mean([np.mean(rows, axis=0) for rows in gains.values()], axis=0)
    ties = np.flatnonzero(score_tie(score, score.max()))
    idx = ties[np.argmin((grid[ties]**2).sum(axis=1))]
    return grid[idx], norm, len(ties)


def evaluate(panel, models):
    group, x, utility = panel
    r = group.iloc[0]
    # B8 is an external benchmark. No fitted objective sees the reference thresholds.
    eligible = (group.scale >= r.scale) & (group.max_imbalance <= r.max_imbalance + .1)
    bounded = (group.longest <= max(6, r.longest)) & (group.qubits <= 1.5*r.qubits)
    scores = {"Ocean": np.where(np.arange(len(x)) == 0, 0., np.inf),
              "Random": np.zeros(len(x)), "B8": np.where(eligible, group.error, np.inf),
              "Bounded": np.where(bounded & (group.max_imbalance <= r.max_imbalance + .1),
                                  x[:, :3].sum(axis=1), np.inf),
              "Legacy R2": x.sum(axis=1), "Legacy R2 three": x[:, :3].sum(axis=1)}
    if "R2" in group:
        scores["R2"] = group["R2"].to_numpy(float)
    scores.update({term: x[:, i] for i, term in enumerate(TERMS[:3])})
    scores.update({name: x @ factors for name, factors in models.items()})
    for name, loss in scores.items():
        pick = shortlist(loss, 1)
        energy = pick @ group.mean_energy.to_numpy()
        chosen = group.loc[pick > 0]
        metrics = {k: pick[pick > 0] @ chosen[k].to_numpy() for k in METRICS}
        rho = compare_objective(loss, -group.mean_energy.to_numpy())["spearman"]
        yield dict(method=name, family=r.family, size=r["size"], rep=r.rep, variant=r.variant,
                   key=r.key, condition=r.condition, bits=r.bits, noise=r.noise, strength=r.strength,
                   control_layout=r.layout, candidates=len(x), rank_pct=100*(pick @ utility),
                   gain_pct=100*(r.mean_energy-energy)/r.span, regret_pct=100*(energy-group.mean_energy.min())/r.span,
                   ground_gain_pp=metrics["ground_pct"]-r.ground_pct, rho=rho,
                   reference_pct=100*pick[0], qubits=pick @ group.qubits, longest=pick @ group.longest,
                   **metrics)


def paired_summary(unit):
    """Resample base instances inside families, keeping both variants and all layouts together."""
    rng = np.random.default_rng(173)
    nominal = unit[unit.condition == 0]
    for (scope, split, method), group in nominal.groupby(["scope", "split", "method"]):
        families = []
        for _, family in group.groupby("family"):
            gains = family.gain_pct.to_numpy()
            families.append(rng.choice(gains, (2000, len(gains))).mean(axis=1))
        lo, hi = np.quantile(np.mean(families, axis=0), [.025, .975])
        yield dict(scope=scope, split=split, method=method, instances=len(group),
                   wins=(group.gain_pct > 1e-12).sum(), losses=(group.gain_pct < -1e-12).sum(),
                   worst_gain_pct=group.gain_pct.min(), lower_pct=lo, upper_pct=hi)


def analyse(data):
    ids = ["key", "condition", "layout", "rule"]
    if data.duplicated([*ids, "trial"]).any() or not data.groupby(ids).size().eq(SEEDS).all():
        raise ValueError("Missing or duplicate trials")
    means = data.groupby(ids, as_index=False).agg(
        {k: "mean" if k in METRICS else "first" for k in data if k not in ids})
    means.to_csv(ROOT / "candidates.csv", index=False)
    results, weights = [], []
    for scope in ("within", "across"):
        pools = list(panels(means, scope))
        # No variants, seeds or layouts from a held-out instance enter its fit.
        for fold in [*SIZES, "large", "replica"]:
            def held(r):
                if fold == "large":
                    return r["size"] == 2
                if fold == "replica":
                    return r.rep == REPLICATES-1
                return r.family == fold

            train, test = [], []
            for panel in pools:
                r = panel[0].iloc[0]
                if held(r):
                    test.append(panel)
                elif r.condition == 0:
                    train.append(panel)
            if not test or not train:
                continue
            models = {}
            dim = 3 if scope == "within" else 5
            for label, d, floor in [("Fit 3", 3, False), ("Floor", dim, True), ("Fit 5", 5, False)]:
                if d > dim:
                    continue
                w, norm, ties = fit(train, d, floor)
                models[label] = w/norm
                weights.append(dict(scope=scope, fold=fold, method=label, ties=ties,
                                    **dict(zip(TERMS, w)), **{"norm_"+k: v for k, v in zip(TERMS, norm)}))
            for panel in test:
                for row in evaluate(panel, models):
                    results.append(dict(scope=scope, fold=fold, **row))
    scores = pd.DataFrame(results)
    scores.to_csv(ROOT / "panels.csv", index=False)
    pd.DataFrame(weights).to_csv(ROOT / "settings.csv", index=False)
    scores["split"] = scores.fold.where(~scores.fold.isin(SIZES), "family")
    columns = ["rank_pct", "gain_pct", "regret_pct", "rho", "ground_gain_pp", "intact_pct",
               "feasible_pct", "good10_pct", "reference_pct", "qubits", "longest"]
    keys = ["scope", "split", "method", "condition"]
    unit = scores.groupby([*keys, "family", "size", "rep"])[columns].mean().reset_index()
    unit.to_csv(ROOT / "instances.csv", index=False)
    paired = pd.DataFrame(paired_summary(unit))
    paired.to_csv(ROOT / "paired.csv", index=False)
    match = ["scope", "split", "method", "family", "size", "rep"]
    stress = unit[unit.condition != 0].merge(unit[unit.condition == 0][match + ["gain_pct"]],
                                           on=match, suffixes=("", "_nominal"), validate="many_to_one")
    stress["change_pct"] = stress.gain_pct - stress.gain_pct_nominal
    stress.to_csv(ROOT / "stress.csv", index=False)
    families = unit.groupby([*keys, "family"])[columns].mean().reset_index()
    families.to_csv(ROOT / "families.csv", index=False)
    summary = families.groupby(keys)[columns].mean().reset_index()
    summary.to_csv(ROOT / "summary.csv", index=False)
    main = summary[(summary.split == "family") & (summary.condition == 0)]
    report = ["# Diverse objective calibration", table(main),
              "## Paired gains against Ocean", table(paired[paired.split == "family"]),
              "The 95% bootstrap intervals resample base instances within families with fitted "
              "models held fixed. They describe instance variation, excluding refitting uncertainty. "
              "Stress changes compare each instance with its own nominal run.",
              "The table holds out one family at a time under nominal programming. "
              "We average layouts and variants within each base instance, then instances within families. "
              "The other splits in summary.csv test larger sizes and held-out replicas separately.",
              "Higher rank_pct means lower mean logical energy (50 for random). Positive gain_pct "
              "means less energy than Ocean, as a percentage of twice the logical coefficient L1 norm. "
              "Regret uses the best observed candidate. Ground gains exclude uncertified cases. "
              "Feasibility and good10 use applicable families only. All outcomes precede descent.",
              "Legacy R2 uses maximum imbalance alone. Floor requires each active normalized weight to be at "
              "least 0.1. Settings are fold-specific. Divide weights by norm columns for use with "
              "legacy normalizers. Only nominal panels enter training. Stress tests share the "
              "same seeds with their nominal controls. Check plan.csv for missing layouts and "
              "compare paired cases in instances.csv before interpreting differences."]
    atomic(ROOT / "report.md", "\n\n".join(report))


def run(stage, workers):
    for folder in ("layouts", "pilot", "full"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    # Execution settings can change between stages and on resume.
    source = Path(__file__).read_bytes().rsplit(b'\nif __name__ == "__main__":', 1)[0]
    fingerprint = hashlib.sha256(source).hexdigest()
    stamp = ROOT / "version.txt"
    if stamp.exists() and stamp.read_text() != fingerprint and stage != "report":
        raise ValueError("Calibration source changed. Choose a fresh output_dir or restore the original source.")
    if stage != "report":
        atomic(stamp, fingerprint)
    plan = pd.read_csv(ROOT / "plan.csv") if stage == "report" else make_plan(workers)
    print(plan.groupby("family").agg(cases=("key", "nunique"), max_qubits=("qubits", "max"),
                                     max_chain=("longest", "max")))
    print("Unavailable cases:", plan.loc[plan.qubits == 0, "key"].tolist())
    print("Full study panels:", len(schedule(plan, False)))
    if stage == "plan":
        return
    pilot = stage == "pilot"
    jobs = schedule(plan, pilot)
    folder = ROOT / ("pilot" if pilot else "full")
    paths = [folder / f"{key}_{k}.csv" for key, k, _ in jobs]
    pending = [job for job, path in zip(jobs, paths) if not path.exists()]
    if stage == "report" and pending:
        raise ValueError(f"Missing {len(pending)} panels. Resume full first.")
    run_jobs(sample_panel, pending, workers)
    data = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    if pilot:
        data.to_csv(ROOT / "pilot.csv", index=False)
        estimate(plan, data, workers)
    else:
        analyse(data)
    print(ROOT)


if __name__ == "__main__":
    stage = "report"  # plan, pilot, full, report
    parallel = True
    workers = 8
    output_dir = ROOT

    if stage not in ("plan", "pilot", "full", "report"):
        raise ValueError("Choose plan, pilot, full or report")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    if parallel and workers < 1:
        raise ValueError("Choose at least one worker")
    ROOT = Path(output_dir).resolve()
    run(stage, min(workers, available) if parallel else 1)
