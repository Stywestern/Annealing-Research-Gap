"""Offline E6–E8. Edit the execution settings at the bottom. No annealing."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

if __name__ in ("__main__", "__mp_main__"):
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        __package__ = "solvers.range_embedding.experiments"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata

from . import benchmark_problem_families as c
from .analyze_embedding_candidates import shortlist, table
from ..r2_objectives import logical_vectors, normalized_error, placement_loads


OUT = c.ROOT.parent / "calibration_interactions_v1"
IDS = ["key", "condition", "layout", "rule"]
STRUCTURE = ["qubit_overhead", "longest", "length_penalty", "chained", "bonds", "length_var"]
LOAD = ["max_imbalance", "mean_I", "rms_I", "p90_I", "p95_I", "over_one", "excess_I",
        "max_rms_load", "max_rms", "thermal_fraction", "thermal_risk"]
FEATURES = [*c.TERMS, "chained", "bonds", "longest", "rms_I", "max_rms_load",
            "over_one", "thermal_fraction", "thermal_risk"]


# For fixed neighbouring logical spins, enumerate the chain's classical states.
# The first and last states are the two aligned orientations.
@lru_cache(maxsize=None)
def states(length):
    return 2. * ((np.arange(1 << length)[:, None] >> np.arange(length)) & 1) - 1.


def thermal(problem, ar, beta, neighbours):
    """Approximate intact probability conditional on independent neighbour spins.

    For each probe, multiply isolated-chain intact probabilities using log space.
    The chains share neighbours, so this factorization is a proxy, not a bound.
    """
    n, probes = neighbours.shape
    fields = np.repeat(ar.h[:, None], probes, axis=1)
    q, r = ar.rows, ar.cols
    ext = ~problem.is_chain
    for a, b in ((q[ext], r[ext]), (r[ext], q[ext])):
        np.add.at(fields, a, ar.J[ext, None] * neighbours[problem.owner[b]])
    chains = [[] for _ in range(n)]
    edges = [[] for _ in range(n)]
    for i, v in enumerate(problem.owner):
        chains[v].append(i)
    for k in np.flatnonzero(problem.is_chain):
        edges[problem.owner[q[k]]].append(k)

    log_intact = np.zeros(probes)
    broken = 0.
    for sites, bonds in zip(chains, edges):
        if len(sites) == 1:
            continue
        spins = states(len(sites))
        pos = {site: j for j, site in enumerate(sites)}
        internal = sum(ar.J[k]*spins[:, pos[q[k]]]*spins[:, pos[r[k]]] for k in bonds)
        log_w = -beta * (spins @ fields[sites] + internal[:, None])
        aligned = np.logaddexp(log_w[0], log_w[-1])
        log_p = -np.logaddexp(0., logsumexp(log_w[1:-1], axis=0) - aligned)
        broken -= np.expm1(log_p).mean()
        log_intact += log_p
    return broken/n, max(0., np.log(probes) - logsumexp(log_intact))


def features(problem, cycle, beta, neighbours):
    ar = cycle.corrected
    loads = placement_loads(problem, ar, c.MAX_CHAIN)
    # Distribution across non-singleton chains. Singletons have zero break risk.
    values = np.array([v["imbalance"] for v in loads["per_chain"].values()] or [0.])
    lengths = np.array(list(map(len, problem.embedding.values())))
    rms = np.sqrt(np.mean(values**2))
    fraction, risk = thermal(problem, ar, beta, neighbours)
    ref, actual = logical_vectors(problem.logical, problem.effective_logical(ar))
    return dict(check_scale=cycle.factor, check_error=normalized_error(ref, actual/cycle.factor),
                check_max=values.max(), chained=np.mean(lengths > 1), length_var=lengths.var(),
                bonds=int(problem.is_chain.sum()), mean_I=values.mean(), rms_I=rms,
                p90_I=np.quantile(values, .9), p95_I=np.quantile(values, .95),
                over_one=np.mean(values > 1), excess_I=np.maximum(values-1, 0).sum(),
                max_rms_load=loads["max_rms"], max_rms=np.hypot(values.max(), rms)/np.sqrt(2),
                thermal_fraction=fraction, thermal_risk=risk)


def rebuild(job):
    key, conditions, probes, cache = job
    path = cache / f"{key}.csv"
    if path.exists():
        return
    record = json.loads((c.ROOT / "layouts" / f"{key}.json").read_text())
    seed = record["seed"]
    logical, _, _, _ = c.instance(record["family"], record["size"], seed, record["variant"])
    hw = c.hardware()
    beta = c.SAFreezeout(hw, c.Schedule.from_csv(), freeze_s=.6).beta_final()
    # Reuse probes for every candidate. They contain no measured states or optima.
    neighbours = np.random.default_rng(173).choice([-1., 1.], (len(logical.variables), probes))
    rows = []
    for layout, mapping in record["maps"].items():
        model = c.PhysicalModel(logical, hw, dict(zip(logical.variables, mapping)))
        reused = {}
        for condition in conditions:
            bits, _, factor = c.CONDITIONS[condition]
            # R2 scores corrected, noise-free programming even on ICE stress panels.
            if (bits, factor) not in reused:
                programmer = c.R2(logical, hw, c.programming(hw, bits)).programmer
                panel = {}
                for rule, problem in c.allocations(model, seed, factor):
                    start = perf_counter()
                    values = features(problem, programmer.program(problem.ideal), beta, neighbours)
                    panel[rule] = dict(**values, feature_ms=1000*(perf_counter()-start))
                reused[bits, factor] = panel
            for rule, values in reused[bits, factor].items():
                rows.append(dict(key=key, layout=layout, condition=condition, rule=rule, **values))
    c.atomic(path, pd.DataFrame(rows).to_csv(index=False))


def load(workers, probes):
    data = pd.read_csv(c.ROOT / "candidates.csv")
    if data.duplicated(IDS).any() or data[c.TERMS + ["mean_energy", "broken_pct", "intact_pct"]].isna().any().any():
        raise ValueError("Expected complete, unique, seed-averaged diverse candidates")
    plan = pd.read_csv(c.ROOT / "plan.csv")
    expected = {(k, i) for k, i, _ in c.schedule(plan, False)}
    if set(zip(data.key, data.condition)) != expected:
        raise ValueError("The saved candidate panels do not match the full plan")
    fingerprint = hashlib.sha256((c.ROOT / "candidates.csv").read_bytes())
    for source in (Path(__file__), Path(c.__file__), Path(__file__).resolve().parents[1] / "r2_objectives.py"):
        fingerprint.update(source.read_bytes().rsplit(b'\nif __name__ == "__main__":', 1)[0])
    cache = OUT / f"cache_{probes}_{fingerprint.hexdigest()[:12]}"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(key, sorted(group.condition.unique()), probes, cache) for key, group in data.groupby("key")]
    c.run_jobs(rebuild, [job for job in jobs if not (cache / f"{job[0]}.csv").exists()], workers)
    rebuilt = pd.concat([pd.read_csv(cache / f"{job[0]}.csv") for job in jobs], ignore_index=True)
    # Stage E dropped duplicate allocations. Only the retained IDs have outcomes.
    data = data.merge(rebuilt, how="left", on=IDS, validate="one_to_one")
    for saved, check in (("scale", "check_scale"), ("error", "check_error"), ("max_imbalance", "check_max")):
        ok = np.isclose(data[saved], data.pop(check), atol=1e-10, rtol=1e-7)
        if not ok.all():
            raise ValueError(f"Replay mismatch in {saved}: {data.loc[~ok, IDS].head()}")
    if not np.isfinite(data[FEATURES].to_numpy()).all():
        raise ValueError("Nonfinite features")
    data.to_csv(OUT / "features.csv", index=False)
    return data


# Learn how terms interact using only training panels. Centering inside a panel
# is equivalent to fitting pairwise differences with a squared-error loss.
def learn(train, test, columns, quadratic):
    x = train[columns].to_numpy(float)
    scale = np.quantile(x, .9, axis=0)
    scale[scale <= 0] = 1.
    i, j = np.triu_indices(len(columns))

    def design(frame):
        z = np.log1p(frame[columns].to_numpy(float)/scale)
        return np.column_stack((z, z[:, i]*z[:, j])) if quadratic else z

    z = design(train)
    groups = train.groupby("panel")
    centered = z - pd.DataFrame(z).groupby(train.panel.to_numpy()).transform("mean").to_numpy()
    # Every instance gets equal weight independent of layout and candidate counts.
    weights = 1./(groups.key.transform("size") * train.groupby("key").panel.transform("nunique"))
    weights = weights.to_numpy()/weights.sum()
    gram = (centered.T * weights) @ centered
    # Smaller energy ranks are better. A fixed ridge penalty limits overfitting.
    targets = train[["energy_rank", "break_rank", "failure_rank"]].to_numpy()
    coef = np.linalg.solve(gram + .001*np.eye(len(gram)), (centered.T * weights) @ targets)
    return design(test) @ coef


def predict(data, scope, split):
    keys = ["key", "condition"] + (["layout"] if scope == "within" else [])
    frame = data.copy()
    groups = frame.groupby(keys)
    frame["panel"] = groups.ngroup()
    count = groups.key.transform("size")
    for name, col in (("energy_rank", "mean_energy"), ("break_rank", "broken_pct"),
                      ("failure_rank", "intact_pct")):
        rank = groups[col].rank(ascending=col != "intact_pct")
        frame[name] = (rank - 1)/(count-1).clip(lower=1)
    if split == "family":
        folds = [frame.family == family for family in frame.family.unique()]
    elif split == "large":
        folds = [frame["size"] == 2]
    else:
        folds = [frame.rep == c.REPLICATES-1]
    for held in folds:
        train = frame[~held & (frame.condition == 0) & (count > 1)]
        test = frame[held].copy()
        for label, cols, nonlinear in (("Linear", FEATURES, False), ("Interactions", FEATURES, True),
                                       ("Fast", FEATURES[:-2], True)):
            scores = learn(train, test, cols, nonlinear)
            test[label] = scores[:, 0]
            if label == "Interactions":
                test["Break model"] = scores[:, 1]
                test["Intact model"] = scores[:, 2]
        yield test


def correlations(loss, targets):
    """Panel-wise Spearman correlations. Constant quantities have undefined ranks."""
    ranks = rankdata(np.vstack([loss, targets]), axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=1, keepdims=True)
    ranks /= np.where(norms > 0, norms, np.nan)
    return ranks[:len(loss)] @ ranks[len(loss):].T


def evaluate(group, x, utility, scope, split):
    ref = group.iloc[0]
    # One-factor controls, followed by the two aggregates and their learned alternatives.
    names = [*LOAD, "inverse_scale", "error", "Linear", "Interactions", "Fast", "Break model", "Intact model"]
    if scope == "across":
        names += STRUCTURE
    scores = {k: group[k].to_numpy(float) for k in names}
    scores["Legacy R2"] = x.sum(axis=1)
    scores["R2"] = x[:, [0, 2, 3, 4]].sum(axis=1) + scores["max_rms"]
    scores["Random"] = np.zeros(len(x))
    scores["Ocean"] = np.arange(len(x))
    loss = np.stack(list(scores.values()))
    targets = group[["mean_energy", "broken_pct", "intact_pct"]].to_numpy(copy=True).T
    targets[2] = 100 - targets[2]
    rho = correlations(loss, targets)
    rho[-1] = np.nan  # Ocean only defines a reference, not an ordering.
    picks = np.stack([shortlist(row, 1) for row in loss])
    metrics = ["mean_energy", "broken_pct", "intact_pct", "ground_pct", "feasible_pct", "good10_pct"]
    selected = picks @ group[metrics].to_numpy(float)
    for j, method in enumerate(scores):
        energy, broken, intact, ground, feasible, good = selected[j]
        yield dict(scope=scope, split=split, family=ref.family, size=ref["size"], rep=ref.rep,
                   variant=ref.variant, key=ref.key, condition=ref.condition, method=method,
                   layout=ref.layout if scope == "within" else "all", candidates=len(x),
                   rank_pct=100*(picks[j] @ utility), gain_pct=100*(ref.mean_energy-energy)/ref.span,
                   regret_pct=100*(energy-targets[0].min())/ref.span,
                   fewer_breaks_pp=ref.broken_pct-broken, intact_gain_pp=intact-ref.intact_pct,
                   ground_gain_pp=ground-ref.ground_pct, feasible_gain_pp=feasible-ref.feasible_pct,
                   good10_gain_pp=good-ref.good10_pct, reference_pct=100*picks[j, 0],
                   energy_rho=rho[j, 0], break_rho=rho[j, 1], failure_rho=rho[j, 2])


def matched_layouts(data):
    """Compare geometry at fixed qubit count, rule, strength and programming settings."""
    keys = ["key", "family", "condition", "rule", "qubits"]
    cols = keys + ["span", "length_penalty", "chained", "mean_energy", "broken_pct", "intact_pct"]
    spread = data.loc[data.layout == "spread", cols]
    longer = data.loc[data.layout == "long", cols]
    pairs = longer.merge(spread, on=keys, suffixes=("_long", "_spread"), validate="one_to_one")
    pairs = pairs[pairs.length_penalty_long > pairs.length_penalty_spread].copy()
    pairs["gain_pct"] = 100*(pairs.mean_energy_spread-pairs.mean_energy_long)/pairs.span_long
    pairs["fewer_breaks_pp"] = pairs.broken_pct_spread-pairs.broken_pct_long
    pairs.to_csv(OUT / "matched_layouts.csv", index=False)
    control = pairs[(pairs.condition == 0) & (pairs.rule == "ocean")]
    return control.groupby("family").agg(pairs=("key", "size"), gain_pct=("gain_pct", "mean"),
                                         fewer_breaks_pp=("fewer_breaks_pp", "mean")).reset_index()


def report(data, scores, probes):
    scores.to_csv(OUT / "panels.csv", index=False)
    keys = ["scope", "split", "condition", "method"]
    metrics = list(scores.columns[scores.columns.get_loc("rank_pct"):])
    unit = scores.groupby(keys + ["family", "size", "rep"])[metrics].mean().reset_index()
    unit.to_csv(OUT / "instances.csv", index=False)
    family = unit.groupby(keys + ["family"])[metrics].mean().reset_index()
    family.to_csv(OUT / "families.csv", index=False)
    summary = family.groupby(keys)[metrics].mean().reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    main = summary[(summary.split == "family") & (summary.condition == 0)]
    # Bootstrap each method against the same R2 outcomes for the same instance.
    idx = ["scope", "split", "condition", "family", "size", "rep"]
    baseline = unit[unit.method == "R2"][idx + ["gain_pct"]]
    paired = unit.merge(baseline, on=idx, suffixes=("", "_r2"), validate="many_to_one")
    paired["gain_pct"] -= paired.gain_pct_r2
    intervals = pd.DataFrame(c.paired_summary(paired))
    intervals.to_csv(OUT / "paired_vs_r2.csv", index=False)
    matched = matched_layouts(data)
    focus = ["Ocean", "Random", "Legacy R2", "R2", "Linear", "Interactions", "Fast",
             "Break model", "Intact model", "thermal_risk"]
    cases = data[(data.key == "dispatch_2_1_0") & (data.condition == 0) & (data.layout == "base")]
    lines = ["# E6–E8  Chain stability and decoded energy",
             f"Replayed {len(data):,} candidate rows. Median feature time {data.feature_ms.median():.2f} ms. "
             f"Thermal estimates use {probes} shared random neighbour configurations at nominal freeze-out.",
             "We hold out one family at a time. We train on nominal panels from the other families. "
             "Additional splits in summary.csv hold out the largest size or the last replica. "
             "We average layouts and variants within base instances, then instances within families.",
             "## E6  Concentrated versus spread growth",
             "Positive values favor concentrated growth at equal qubit count with Ocean allocation. "
             "The two geometries may also change where couplers are available.", table(matched),
             "## E7  Break prediction",
             "Positive correlations mean lower scores track lower energy, fewer broken chains or fewer "
             "reads with any break. Constant panels are omitted from correlation means. "
             "max_rms combines maximum and RMS imbalance across chained variables. "
             "max_rms_load is the distinct R2 local field statistic. Thermal risk is a conditional "
             "equilibrium approximation. The emulator need not equilibrate.",
             table(main[main.method.isin(LOAD + STRUCTURE + ["Break model", "Intact model", "R2"])][
                 ["scope", "method", "break_rho", "failure_rho", "energy_rho", "fewer_breaks_pp", "intact_gain_pp"]]),
             "### Dispatch failure on the same layout", table(cases[[
                 "rule", "max_imbalance", "rms_I", "max_rms", "thermal_fraction", "broken_pct", "mean_energy"]]),
             "## E8  Candidate selection",
             "Linear and Interactions use the same log-transformed features. Interactions adds squares "
             "and pairwise products. Fast omits thermal features. Break model learns broken fraction "
             "ranks. Intact model ranks by the chance of any break in a read. Rank 50 is random. "
             "Gains compare to Ocean. Positive energy "
             "gain means lower mean energy, expressed as a percentage of twice the coefficient L1 norm.",
             table(main[main.method.isin(focus)][["scope", "method", "rank_pct", "gain_pct", "ground_gain_pp",
                                                   "fewer_breaks_pp", "intact_gain_pp", "reference_pct"]]),
             "## Paired energy differences against R2",
             "Positive favors the listed method. The 95% bootstrap intervals resample base instances "
             "within family with fixed fitted models. These are exploratory comparisons on reused data.",
             table(intervals[(intervals.split == "family") & intervals.method.isin(focus)])]
    c.atomic(OUT / "report.md", "\n\n".join(lines))


def run(workers, probes):
    if workers < 1 or probes < 1:
        raise ValueError("Use positive workers and probes")
    data = load(workers, probes)
    rows = []
    for scope in ("within", "across"):
        for split in ("family", "large", "replica"):
            print(f"Scoring {scope} / {split}", flush=True)
            for frame in predict(data, scope, split):
                for panel in c.panels(frame, scope):
                    rows.extend(evaluate(*panel, scope, split))
    report(data, pd.DataFrame(rows), probes)
    print(OUT / "report.md")


if __name__ == "__main__":
    parallel = True
    workers = 8
    probes = 32

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    run(min(workers, available) if parallel else 1, probes)
