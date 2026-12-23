"""Final comparison. Edit the execution block and run this file directly.

Fit once on the old nominal panels, then sample fresh cases with matched seeds.
A report run only reads completed test panels. No existing studies are modified.
"""
import hashlib
import json
import os
import sys
from dataclasses import replace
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

from . import benchmark_problem_families as c
from .analyze_embedding_candidates import shortlist, table
from ..r2_objectives import R2, AnalyticalLinear, AnalyticalNonlinear, LearnedNonlinear, SearchFeatures
from ..r5_evaluation import compare_objective


ROOT = c.ROOT.parent / "calibration_final_v1"
TRAIN = c.ROOT / "candidates.csv"
FEATURES = list(SearchFeatures._fields)
IDS = ["key", "layout", "rule"]
CONDITIONS = {"nominal": (12, 0.), "stress": (10, .005)}
WEIGHTS = (.5, .3, .2)
RIDGE = .001
READS, SEEDS, SWEEPS = 100, 3, 1000
METHODS = ["Ocean", "Random", "Legacy R2", "R2", "Analytical linear",
           "Analytical nonlinear", "Power 4", "Product", "Learned nonlinear"]


def replay(key):
    """Reconstruct angular distortion from the actual corrected coefficient vectors."""
    record = json.loads((c.ROOT / "layouts" / f"{key}.json").read_text())
    seed = record["seed"]
    bqm, _, _, _ = c.instance(record["family"], record["size"], seed, record["variant"])
    hw = c.hardware()
    objective = AnalyticalLinear(bqm, hw, c.programming(hw, 12), max_chain_length=c.MAX_CHAIN)
    rows = []
    for layout, chains in record["maps"].items():
        model = c.PhysicalModel(bqm, hw, dict(zip(bqm.variables, chains)))
        for rule, problem in c.allocations(model, seed, 1.):
            rows.append(dict(key=key, layout=layout, rule=rule, **objective.measure(problem)._asdict()))
    c.atomic(ROOT / "training" / f"{key}.csv", pd.DataFrame(rows).to_csv(index=False))


def fit(workers):
    old = pd.read_csv(TRAIN)
    old = old[old.condition == 0]
    keys = sorted(old.key.unique())
    plan = pd.read_csv(c.ROOT / "plan.csv")
    if set(keys) != set(plan.loc[plan.qubits > 0, "key"]) or not np.isfinite(old.mean_energy).all():
        raise ValueError("Training data does not cover the completed nominal study")
    paths = [ROOT / "training" / f"{key}.csv" for key in keys]
    c.run_jobs(replay, [k for k, p in zip(keys, paths) if not p.exists()], workers)
    features = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    data = old.merge(features, on=IDS, how="left", validate="one_to_one", suffixes=("_old", ""))
    for term in c.TERMS:
        if not np.allclose(data[term], data[term+"_old"], rtol=1e-7, atol=1e-10):
            raise ValueError(f"Training replay mismatch for {term}")
    x = data[FEATURES].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid training measurements")
    components = np.stack([SearchFeatures(*row).components() for row in x])

    def scales(values):
        q = np.quantile(values, .9, axis=0)
        return np.where(q > 0, q, 1.)

    # Learn relative mean-energy ranks. Every logical configuration has equal mass.
    norm = scales(x)
    design = LearnedNonlinear.design(x, norm)
    groups = data.groupby("key")
    count = groups.mean_energy.transform("size").to_numpy()
    target = (groups.mean_energy.rank().to_numpy()-1)/(count-1) - .5
    z = design - pd.DataFrame(design).groupby(data.key.to_numpy()).transform("mean").to_numpy()
    weighted = z.T / (count * len(keys))
    coef = np.linalg.solve(weighted @ z + RIDGE*np.eye(z.shape[1]), weighted @ target)
    params = dict(analytical=dict(weights=WEIGHTS, normalizers=scales(components).tolist()),
                  learned=dict(features=FEATURES, normalizers=norm.tolist(), coefficients=coef.tolist()))
    c.atomic(ROOT / "parameters.json", json.dumps(params, indent=2))
    print(f"Frozen parameters from {len(data)} candidates on {len(keys)} training configurations.")


def cases():
    # Independent seeds for each new base problem. Alternate baseline and stressed coefficients.
    for i, family in enumerate(c.SIZES):
        if family == "opf":
            continue
        for size in (1, 2):
            for rep in range(2):
                seed = 20100 + 103*i + 11*size + rep
                yield dict(key=f"{family}_{size}_{rep}", family=family, size=size, rep=rep,
                           variant=rep, seed=seed)
    for network in ("case9", "case30"):
        for rep in range(2):
            for variant in (0, 1):
                yield dict(key=f"{network}_{rep}_{variant}", family=network, size=2,
                           rep=rep, variant=variant, seed=30400 + 10*int(network[4:]) + rep)


def instance(job):
    if job["family"] in c.SIZES:
        return c.instance(job["family"], job["size"], job["seed"], job["variant"])
    import pandapower.networks as pn
    from solvers.qubo_formulator import QuboFormulator
    net = getattr(pn, job["family"])()
    net.load.loc[:, "p_mw"] *= (1., .95)[job["rep"]]
    # Align aggregate active demand to the same MW grid as the generators.
    step = 5.
    demand = net.load.p_mw.sum()
    net.load.loc[:, "p_mw"] *= round(demand/step)*step/demand
    encoding = "bounded" if job["variant"] else "radix"
    model = QuboFormulator(mw_precision=step, encoding=encoding).formulate(net)
    return model.bqm.spin, None, {"model": model}, None


def prepare(job):
    path = ROOT / "layouts" / (job["key"] + ".json")
    if path.exists():
        return json.loads(path.read_text())
    record = dict(**job, maps={}, reason="")
    try:
        bqm, _, _, native = instance(job)
    except (ValueError, NotImplementedError) as exc:
        if job["family"] in c.SIZES:
            raise
        record["reason"] = str(exc)
    else:
        record["logical"] = len(bqm.variables)
        record["maps"] = c.layouts(bqm, native, job["seed"])
        if not record["maps"]:
            record["reason"] = "No valid layout under the chain cap"
    c.atomic(path, json.dumps(record))
    return record


def objectives(bqm, hw, config):
    params = json.loads((ROOT / "parameters.json").read_text())
    args = (bqm, hw, config)
    settings = dict(**params["analytical"], max_chain_length=c.MAX_CHAIN)
    return {"R2": R2(*args, max_chain_length=c.MAX_CHAIN),
            "Analytical linear": AnalyticalLinear(*args, **settings),
            "Analytical nonlinear": AnalyticalNonlinear(*args, **settings),
            "Power 4": AnalyticalNonlinear(*args, power=4, **settings),
            "Product": AnalyticalNonlinear(*args, product=True, **settings),
            "Learned nonlinear": LearnedNonlinear(*args, max_chain_length=c.MAX_CHAIN, **params["learned"])}


def sample(task):
    key, condition = task
    record = json.loads((ROOT / "layouts" / f"{key}.json").read_text())
    maps = record.pop("maps")
    record.pop("reason")
    seed = record["seed"]
    bqm, optimum, meta, _ = instance(record)
    hw = c.hardware()
    bits, ice = CONDITIONS[condition]
    config = replace(c.programming(hw, bits), ice_sigma_h=ice, ice_sigma_j=ice)
    methods = objectives(bqm, hw, config)
    sampler = c.SAFreezeout(hw, c.Schedule.from_csv(), freeze_s=.6, num_sweeps=SWEEPS)
    device = c.EmulatedQPU(hw, config, sampler)
    span = 2*sum(map(abs, [*bqm.linear.values(), *bqm.quadratic.values()]))
    rows = []
    for layout, chains in maps.items():
        model = c.PhysicalModel(bqm, hw, dict(zip(bqm.variables, chains)))
        seen = set()
        for rule, problem in c.allocations(model, seed, 1.):
            ar = problem.ideal
            signature = tuple(a.tobytes() for a in (ar.h, ar.rows, ar.cols, ar.J))
            if signature in seen:
                continue
            seen.add(signature)
            start = perf_counter()
            values = methods["R2"].measure(problem)
            feature_ms = 1000*(perf_counter()-start)
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid features in {task}, {layout}, {rule}")
            scores = {name: method.loss(values) for name, method in methods.items()}
            scores["Legacy R2"] = sum(values[:5])
            for j in range(SEEDS):
                trial = seed*100+j
                run = device.sample(problem, seed=trial, num_reads=READS, reads_per_programming=READS,
                                    output_vartype=c.dimod.SPIN, postprocess="raw",
                                    chain_break_method="majority", include_provenance=False)
                raw = run.raw_sampleset
                if len(raw) != READS or not np.all(raw.record.num_occurrences == 1):
                    raise ValueError("Expected unaggregated raw reads")
                rows.append(dict(**record, condition=condition, layout=layout, rule=rule, trial=trial,
                                 span=span, qubits=len(ar.h), feature_ms=feature_ms, **values._asdict(),
                                 **scores, **c.outcomes(raw, bqm, optimum, meta)))
    c.atomic(ROOT / "trials" / f"{key}_{condition}.csv", pd.DataFrame(rows).to_csv(index=False))


METRICS = ["gain_pct", "rank_pct", "energy_rho", "ground_gain_pp", "feasible_gain_pp",
           "good10_gain_pp", "fewer_breaks_pp", "intact_gain_pp", "qubits", "chained_pct",
           "longest", "correlation", "reference_pct"]


def compare(group, utility, scope):
    ref = group.iloc[0]
    for method in METHODS:
        if method == "Ocean":
            loss = np.arange(len(group))
        elif method == "Random":
            loss = np.zeros(len(group))
        else:
            loss = group[method].to_numpy(float)
        pick = shortlist(loss, 1)
        rho = None if method == "Ocean" else compare_objective(loss, -group.mean_energy.to_numpy())["spearman"]
        yield dict(scope=scope, condition=ref.condition, family=ref.family, size=ref["size"],
                   rep=ref.rep, variant=ref.variant, key=ref.key, method=method,
                   layout=ref.layout if scope == "within" else "all", candidates=len(group),
                   gain_pct=100*(ref.mean_energy - pick @ group.mean_energy)/ref.span,
                   rank_pct=100*(pick @ utility), energy_rho=rho,
                   ground_gain_pp=pick @ group.ground_pct-ref.ground_pct,
                   feasible_gain_pp=pick @ group.feasible_pct-ref.feasible_pct,
                   good10_gain_pp=pick @ group.good10_pct-ref.good10_pct,
                   fewer_breaks_pp=ref.broken_pct-pick @ group.broken_pct,
                   intact_gain_pp=pick @ group.intact_pct-ref.intact_pct,
                   qubits=pick @ group.qubits, chained_pct=100*(pick @ group.chained),
                   longest=pick @ group.longest, correlation=pick @ (1-group.distortion**2/2),
                   reference_pct=100*pick[0])


def report(paths):
    def read_trials(path):
        frame = pd.read_csv(path)
        # Preserve the meaning of both score columns in archived trials.
        if "R2 max+RMS" in frame:
            frame.rename(columns={"R2": "Legacy R2", "R2 max+RMS": "R2"}, inplace=True)
        return frame

    trials = pd.concat([read_trials(p) for p in paths], ignore_index=True)
    ids = IDS + ["condition"]
    if trials.duplicated(ids + ["trial"]).any() or not trials.groupby(ids).size().eq(SEEDS).all():
        raise ValueError("Missing or duplicate trial seeds")
    means = trials.groupby(ids, as_index=False).agg(
        {k: "mean" if k in c.METRICS else "first" for k in trials if k not in ids})
    for col in c.METRICS:
        if col not in means:
            means[col] = np.nan
    means.to_csv(ROOT / "candidates.csv", index=False)
    panels = pd.DataFrame(row for scope in ("across", "within")
                          for group, _, utility in c.panels(means, scope)
                          for row in compare(group, utility, scope))
    panels.to_csv(ROOT / "panels.csv", index=False)
    keys = ["scope", "condition", "method"]
    units = panels.groupby(keys + ["family", "size", "rep"])[METRICS].mean().reset_index()
    units.to_csv(ROOT / "instances.csv", index=False)
    families = units.groupby(keys + ["family"])[METRICS].mean().reset_index()
    families.to_csv(ROOT / "families.csv", index=False)
    summary = families.groupby(keys)[METRICS].mean().reset_index()
    summary.to_csv(ROOT / "summary.csv", index=False)

    # Pair methods on the same instances, keeping both OPF encodings together.
    intervals = []
    match = ["scope", "condition", "family", "size", "rep"]
    for baseline in ("Ocean", "R2", "Analytical linear"):
        control = units.loc[units.method == baseline, match + ["gain_pct"]]
        paired = units.merge(control, on=match, suffixes=("", "_ref"), validate="many_to_one")
        paired["gain_pct"] -= paired.gain_pct_ref
        paired["split"] = paired.condition
        paired["condition"] = 0
        for row in c.paired_summary(paired):
            row["condition"] = row.pop("split")
            intervals.append(dict(baseline=baseline, **row))
    intervals = pd.DataFrame(intervals)
    intervals.to_csv(ROOT / "paired.csv", index=False)
    main = summary[summary.condition == "nominal"]
    lines = ["# Final objective comparison",
             f"{means.key.nunique()} fresh configurations, {len(means)} candidate rows, "
             f"{len(trials)*READS:,} raw reads. Median shared feature time {means.feature_ms.median():.2f} ms.",
             "The primary outcome is lower mean decoded energy across layouts at 12 bits. "
             "Positive gain_pct means improvement over Ocean, in percent of twice the logical "
             "coefficient L1 norm. Rank 50 is random. Other gains are percentage points. "
             "Ground, feasibility and good10 cover applicable families. Within-layout comparisons "
             "use Ocean on that layout. Across-layout comparisons use Ocean on the compact base.",
             "The analytical models share 50/30/20 weights and training-only 90th percentile scales. "
             "Analytical nonlinear uses power two. Power four and Product are secondary checks. "
             "The learned model uses the same across-layout training fit in both scopes. "
             "Stress combines 10-bit DAC and ICE sigma 0.005. We average within each base problem "
             "before weighting families equally. See plan.csv for excluded cases.",
             "## Nominal results", table(main[["scope", "method", *METRICS[:8]]]),
             "## Resource use and reconstructed landscape",
             table(main[["scope", "method", *METRICS[8:]]]),
             "## Across-layout paired gains against R2",
             "Intervals resample base problems within each family. The small number of independent "
             "networks limits generalization. Encodings of the same network and load stay paired.",
             table(intervals[(intervals.baseline == "R2") & (intervals.scope == "across")
                             & (intervals.condition == "nominal")]),
             "## Stress results", table(summary[(summary.condition == "stress") &
                                                (summary.scope == "across")][["method", *METRICS[:8]]])]
    c.atomic(ROOT / "report.md", "\n\n".join(lines))
    print(ROOT / "report.md")


def run(stage, workers):
    if stage not in ("plan", "full", "report") or workers < 1:
        raise ValueError("Choose plan, full or report and a positive worker count")
    for folder in ("training", "layouts", "trials"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(TRAIN.read_bytes())
    for path in (Path(__file__), Path(c.__file__), Path(__file__).resolve().parents[1] / "r2_objectives.py"):
        digest.update(path.read_bytes().rsplit(b'\nif __name__ == "__main__":', 1)[0])
    stamp = ROOT / "version.txt"
    if stage != "report":
        if stamp.exists() and stamp.read_text() != digest.hexdigest():
            raise ValueError("Study changed. Choose a new ROOT before sampling.")
        c.atomic(stamp, digest.hexdigest())
        records = c.run_jobs(prepare, list(cases()), workers)
        plan = pd.DataFrame(dict(**{k: v for k, v in r.items() if k != "maps"}, layouts=len(r["maps"]),
                                 max_qubits=max((sum(map(len, m)) for m in r["maps"].values()), default=0))
                            for r in records).sort_values("key")
        c.atomic(ROOT / "plan.csv", plan.to_csv(index=False))
    plan = pd.read_csv(ROOT / "plan.csv")
    print(plan.groupby("family").agg(configurations=("key", "size"), layouts=("layouts", "sum"),
                                     max_qubits=("max_qubits", "max")))
    if (plan.layouts == 0).any():
        print("Unavailable configurations", plan.loc[plan.layouts == 0, ["key", "reason"]])
    jobs = [(key, condition) for key in plan.loc[plan.layouts > 0, "key"] for condition in CONDITIONS]
    print("Maximum reads before deduplication:", plan.layouts.sum()*len(CONDITIONS)*(3+c.DRAWS)*READS*SEEDS)
    if stage == "plan":
        return
    paths = [ROOT / "trials" / f"{key}_{condition}.csv" for key, condition in jobs]
    if stage == "full":
        if not (ROOT / "parameters.json").exists():
            fit(workers)
        c.run_jobs(sample, [j for j, p in zip(jobs, paths) if not p.exists()], workers)
    if not paths or not all(p.exists() for p in paths):
        raise ValueError("Incomplete trial panels. Resume the full study.")
    report(paths)


if __name__ == "__main__":
    stage = "report"  # plan, full, report
    parallel = True
    workers = 8

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    run(stage, min(workers, available) if parallel else 1)
