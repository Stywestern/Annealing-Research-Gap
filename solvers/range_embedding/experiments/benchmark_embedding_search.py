"""Paired R3 construction, refinement, policy and sampling experiments.

Edit the settings at the bottom. Re-launch to resume. Results are separate from
the original quick benchmark. The search never sees measured sampler outcomes.
"""
import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        __package__ = "solvers.range_embedding.experiments"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import dimod
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import benchmark_problem_families as cases
from . import compare_embedding_objectives as comparison
from .analyze_embedding_candidates import table
from ..r1_model import PhysicalModel
from ..r2_objectives import R2, LearnedNonlinear
from ..r3_search import MOVES, POLICIES, MinorEmbeddingBeamSearch, RefineEmbedding, search


OUTPUT = cases.ROOT.parent / "search_stages_v1"
PARAMS = comparison.ROOT / "parameters.json"
SWITCHES = ("lookahead", "shared", "balanced", "diverse", "stratified")
FAMILIES = ("dispatch", "independent", "frustrated", "maxcut", "partition", "opf")
KEYS = ["family", "size", "instance", "repeat"]
QUALITY = ["qubits", "longest", "chained_pct", "integrity", "distortion", "R2", "learned"]
OUTCOMES = ["energy_pct", "ground_pct", "broken_pct", "intact_pct", "feasible_pct", "good10_pct"]


def problems(full):
    # Each case5 load is distinct. Search repetitions share a problem and sampler seeds.
    for index, family in enumerate(FAMILIES):
        for size in range(3 if full else 1):
            for i in range((4 if family == "opf" else 5) if full else 2):
                seed = 51000 + 1000*index + 100*size + i
                yield dict(family=family, size=size, instance=i, seed=seed, variant=0)
    if full:
        for family in ("case9", "case30"):
            for i in range(2):
                for variant in ((0, 1) if family == "case9" else (0,)):
                    yield dict(family=family, size=variant, instance=i, seed=52000+i, variant=variant)


def problem(spec):
    return comparison.instance(dict(**spec, rep=spec["instance"]))


def evaluate_job(job):
    folder, spec, repeat, cfg = job
    logical, _, _, _ = problem(spec)
    seed = 100*spec["seed"] + repeat*cfg["initial"]
    hw = cases.hardware()
    config = cases.programming(hw, 12)
    cap = cfg["chain_cap"]
    limit = min(len(hw.graph), len(logical.variables)*cap)
    base = R2(logical, hw, config, max_chain_length=cap)
    learned = LearnedNonlinear(logical, hw, config, max_chain_length=cap,
                               **json.loads(PARAMS.read_text())["learned"])

    def metrics(p):
        x = base.measure(p)
        return dict(R2=base.loss(x), learned=learned.loss(x), qubits=len(p.owner), longest=x.longest,
                    integrity=x.components()[1], distortion=x.distortion, chained_pct=100*x.chained)

    def miner(state):
        for i in range(cfg["initial"]):
            found = cases.find_embeddings(state.logical, hw, methods=("minorminer",),
                                          seeds=(seed+i,), timeout=cfg["timeout"], verbose=False)
            for item in found.values():
                yield state.model(item["embedding"]).ocean()

    def guide(target):
        return lambda p: metrics(p)[target]

    beam = MinorEmbeddingBeamSearch(width=cfg["width"], branches=cfg["branches"],
                                   restarts=cfg["restarts"], guide_steps=cfg["guide_steps"])
    improved = replace(beam, **dict.fromkeys(SWITCHES, True))
    common = dict(**spec, repeat=repeat, search_seed=seed, logical=len(logical.variables))
    rows, history, winners, traces = [], [], {}, {}
    small, total = cfg["initial"], cfg["budget"]

    def run(name, method, target="R2", parent=None, count=small):
        # A child inherits its parent's evaluated prefix. Its repeated starting
        # point is excluded from proposal counts, but retained in wall time.
        prefix, elapsed = ([], 0.) if parent is None else traces[parent]
        record = dict(**common, method=name, target=target, parent=parent or "", success=False)
        rows.append(record)
        if parent is not None and parent not in winners:
            record.update(reason="no start", seconds=elapsed, evaluations=len(prefix))
            traces[name] = (prefix, elapsed)
            return

        compact = []

        def score(p):
            values = metrics(p)
            if name == "Minorminer":
                compact.append((p, values))
            return values[target], values

        extra = int(parent is not None)
        result = search(logical, hw, method=method, objective=score, budget=count+extra,
                        max_chain_length=cap, max_qubits=limit, seed=seed + (1 if extra else 0))
        line = list(prefix)
        for trial in result.history[extra:]:
            if trial.loss is None:
                continue
            point = dict(step=len(line)+1, seconds=elapsed+trial.seconds, move=trial.move,
                         loss=trial.loss, best=trial.best_loss, qubits=trial.qubits, longest=trial.longest)
            line.append(point)
            history.append(dict(**common, method=name, **point))
        seconds = elapsed + result.seconds
        traces[name] = (line, seconds)
        record.update(seconds=seconds, evaluations=len(line), stage_seconds=result.seconds,
                      stage_proposals=len(result.history)-extra, **result.diagnostics)
        if name == "Minorminer":
            # Same Minorminer calls, alternate selection by footprint alone.
            label = "Minorminer compact"
            blind = dict(record, method=label, target="qubits", reason="no valid completion")
            if compact:
                p, values = min(compact, key=lambda item: (item[1]["qubits"], item[1]["longest"]))
                blind.update(success=True, reason="", **values)
                winners[label] = p
            best = np.inf
            curve = []
            for point in line:
                best = min(best, point["qubits"])
                curve.append(dict(point, loss=point["qubits"], best=best))
            rows.append(blind)
            traces[label] = (curve, seconds)
        if result.problem is None:
            record["reason"] = "no valid completion"
            return
        winners[name] = result.problem
        record.update(success=True, reason="", **result.components)

    def refine(name, parent, policy, moves=MOVES, target="R2"):
        start = winners[parent].embedding if parent in winners else {}
        run(name, RefineEmbedding(start, policy=policy, moves=moves), target, parent, total-small)

    # A. Single switches and the joint construction change, before any local edits.
    run("Minorminer", miner)
    run("Original", beam)
    for switch in SWITCHES:
        run("Only "+switch, replace(beam, **{switch: True}))
    run("A", improved)
    run("Guide only", replace(beam, guide=guide("R2")))
    run("A guided", replace(improved, guide=guide("R2")))
    run("Original extended", replace(beam, restarts=total), count=total)
    run("A extended", replace(improved, restarts=total//small*beam.restarts), count=total)

    # B. Each move alone on the same start. Fixed probes cannot change the next centre.
    for move in MOVES:
        refine("Only "+move, "Original", "fixed", (move,))
    # C. Same policies on original, improved, and objective-guided construction.
    for parent in ("Original", "A", "A guided"):
        for policy in POLICIES:
            refine(parent+" / "+policy, parent, policy)
    refine("Minorminer / adaptive", "Minorminer", "adaptive")

    # Matched controls: the same search without coefficient ordering or guidance,
    # plus one target at a time, both with and without partial objective scores.
    blind = replace(improved, weighted_order=False)
    run("Compact", blind, "qubits")
    refine("Compact / adaptive", "Compact", "adaptive", target="qubits")
    for target in ("integrity", "distortion", "learned"):
        for guided in (False, True):
            label = target + (" guided" if guided else " unguided")
            constructor = replace(improved, guide=guide(target)) if guided else improved
            run(label, constructor, target)
            refine(label+" / adaptive", label, "adaptive", target=target)

    # Include only completed evaluations at the matched Minorminer deadline.
    deadline = traces["Minorminer"][1]
    for row in rows:
        line, _ = traces[row["method"]]
        for k in (small, total//2, total):
            if len(line) >= k:
                row[f"loss_at_{k}"] = line[k-1]["best"]
        ready = [p for p in line if p["seconds"] <= deadline]
        row["miner_seconds"] = deadline
        row["by_deadline"] = bool(ready)
        if ready:
            row["loss_by_deadline"] = ready[-1]["best"]

    # Store the exact winning chains once per distinct layout. Positions follow BQM order.
    layouts = {}
    for row in rows:
        if row["success"]:
            p = winners[row["method"]]
            chains = [list(map(int, p.embedding[v])) for v in logical.variables]
            key = hashlib.sha256(json.dumps(chains).encode()).hexdigest()[:20]
            layouts[key] = chains
            row["layout_id"] = key
    cases.atomic(folder / "layouts.json", json.dumps(layouts))
    cases.atomic(folder / "history.csv", pd.DataFrame(history).to_csv(index=False))
    cases.atomic(folder / "search.csv", pd.DataFrame(rows).to_csv(index=False))


def sample_job(job):
    folder, spec, _, cfg = job
    logical, optimum, meta, _ = problem(spec)
    hw = cases.hardware()
    sampler = cases.SAFreezeout(hw, cases.Schedule.from_csv(), freeze_s=.6, num_sweeps=cfg["sweeps"])
    device = cases.EmulatedQPU(hw, cases.programming(hw, 12), sampler)
    layouts = json.loads((folder / "layouts.json").read_text())
    span = 2*sum(map(abs, [*logical.linear.values(), *logical.quadratic.values()]))
    rows = []
    for key, chains in layouts.items():
        layout = dict(zip(logical.variables, chains))
        p = PhysicalModel(logical, hw, layout).ocean()
        for i in range(cfg["seeds"]):
            seed = 30000000 + spec["seed"]*10 + i
            result = device.sample(p, seed=seed, num_reads=cfg["reads"], reads_per_programming=cfg["reads"],
                                   output_vartype=dimod.SPIN, postprocess="raw",
                                   chain_break_method="majority", include_provenance=False)
            raw = result.raw_sampleset
            if len(raw) != cfg["reads"] or not np.all(raw.record.num_occurrences == 1):
                raise ValueError("Expected unaggregated raw reads")
            metrics = cases.outcomes(raw, logical, optimum, meta)
            rows.append(dict(layout_id=key, trial=seed, energy_pct=100*metrics["mean_energy"]/span, **metrics))
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["layout_id", "trial", *OUTCOMES])
    cases.atomic(folder / "samples.csv", frame.to_csv(index=False))


def contrasts():
    yield "A guided / adaptive", "Original extended"
    for name in ("Original", "A", "A guided", "A guided / adaptive", "learned guided / adaptive"):
        yield name, "Minorminer"
    for name in ["Only "+s for s in (*SWITCHES, *MOVES)] + ["A", "Guide only"]:
        yield name, "Original"
    yield "A guided", "A"
    for parent in ("Original", "A", "A guided"):
        fixed, greedy = parent+" / fixed", parent+" / greedy"
        yield fixed, parent
        yield greedy, fixed
        for policy in POLICIES[2:]:
            yield parent+" / "+policy, greedy
        for policy in ("greedy", "adaptive"):
            yield parent+" / "+policy, "Original extended" if parent == "Original" else "A extended"
    for policy in POLICIES:
        yield "A / "+policy, "Original / "+policy
        yield "A guided / "+policy, "A / "+policy
    yield "Minorminer / adaptive", "Minorminer"
    for suffix in ("", " / adaptive"):
        yield "A guided"+suffix, "Compact"+suffix
        yield "A guided"+suffix, "Minorminer compact"
        for target in ("learned", "integrity", "distortion"):
            yield target+" guided"+suffix, target+" unguided"+suffix
            yield target+" guided"+suffix, "Compact"+suffix
            yield target+" guided"+suffix, "Minorminer compact"


def paired_results(frame, metrics):
    """Positive deltas favour the first method. Cluster paired repeats before resampling."""
    groups = {name: g.set_index(KEYS) for name, g in frame.groupby("method")}
    higher = {"ground_pct", "feasible_pct", "intact_pct", "good10_pct"}
    for name, control in contrasts():
        left, right = groups[name], groups[control]
        both = left.success & right.success
        diff = right[metrics] - left[metrics]
        for metric in metrics:
            valid = diff[metric] if metric == "seconds" else diff[metric].where(both)
            # Keep encodings and grid resolutions for the same network load together.
            data = valid.dropna().reset_index()
            if data.empty:
                continue
            data.loc[data.family.isin(["case9", "opf"]), "size"] = 0
            values = data.groupby(KEYS[:-1])[metric].mean()
            if metric in higher:
                values = -values
            rng = np.random.default_rng(9021)
            draws = [rng.choice(g.to_numpy(), (2000, len(g))).mean(axis=1)
                     for _, g in values.groupby(level="family")]
            lo, hi = np.quantile(np.mean(draws, axis=0), [.025, .975])
            wins, losses = int((values > 1e-10).sum()), int((values < -1e-10).sum())
            p = binomtest(wins, wins+losses).pvalue if wins+losses else 1.
            yield dict(method=name, control=control, metric=metric, paired_runs=int(both.sum()),
                       only_method=int((left.success & ~right.success).sum()),
                       only_control=int((right.success & ~left.success).sum()),
                       instances=len(values), wins=wins, losses=losses, sign_p=p,
                       gain=values.groupby(level="family").mean().mean(),
                       lower=lo, upper=hi)


def report(root, jobs, sampled):
    frames = []
    for folder, _, _, cfg in jobs:
        frame = pd.read_csv(folder / "search.csv", dtype={"layout_id": str})
        if sampled and frame.success.any():
            trials = pd.read_csv(folder / "samples.csv", dtype={"layout_id": str})
            counts = trials.groupby("layout_id").size()
            if (trials.duplicated(["layout_id", "trial"]).any() or not counts.eq(cfg["seeds"]).all()
                    or set(counts.index) != set(frame.loc[frame.success, "layout_id"])):
                raise ValueError(f"Incomplete measurements in {folder}")
            frame = frame.join(trials.groupby("layout_id").mean(numeric_only=True), on="layout_id")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    metrics = QUALITY + (OUTCOMES if sampled else [])
    for col in metrics:
        if col not in data:
            data[col] = np.nan
    data.to_csv(root / "trials.csv", index=False)
    groups = data.groupby("method")
    summary = groups.agg(runs=("success", "size"), success=("success", "sum"),
                         seconds=("seconds", "median"), evaluations=("evaluations", "mean"),
                         by_deadline=("by_deadline", "sum")).join(groups[metrics].mean()).reset_index()
    summary.to_csv(root / "summary.csv", index=False)
    data.groupby(["family", "size", "method"])[["success", "seconds", *metrics]].mean().to_csv(
        root / "by_problem.csv")
    pairs = pd.DataFrame(paired_results(data, ["seconds", *metrics]))
    # Holm correction per outcome. The sign test concerns win frequency, not mean gain.
    for _, group in pairs.groupby("metric"):
        ordered = group.sign_p.sort_values()
        adjusted = (ordered * np.arange(len(group), 0, -1)).cummax().clip(upper=1.)
        pairs.loc[adjusted.index, "holm_p"] = adjusted
    pairs.to_csv(root / "paired.csv", index=False)
    curves = [k for k in data if k.startswith("loss_at_") or k == "loss_by_deadline"]
    if curves:
        data.groupby(["target", "method"])[curves].agg(["count", "mean"]).to_csv(root / "budgets.csv")

    focus = ["Minorminer", "Minorminer compact", "Original", "A", "A guided", "Original extended", "A extended",
             "A guided / greedy", "A guided / adaptive", "learned guided / adaptive", "Compact / adaptive"]
    short = summary[summary.method.isin(focus)]
    lines = ["# R3 stage comparison",
             "Primary comparison: A guided / adaptive against Original extended at the same proposal "
             "cap, using paired normalized mean decoded energy. Check successful counts and actual "
             "evaluations alongside the complete-case result.",
             "A combines lookahead, shared routes, balanced splitting, beam diversity and restart quotas. "
             "Guided runs score partial induced problems. Fixed evaluates one-step edits of a frozen start. "
             "Greedy and the remaining policies continue from accepted layouts. Compact uses topology alone. "
             "The learned and physical metrics describe the winner of each run's own target.",
             "## Construction and resource use",
             "Success counts include failed attempts. Quality means use successful runs only. "
             "Seconds are median end-to-end search times including inherited construction, excluding sampling. "
             "Use paired.csv for matched comparisons and budgets.csv for incumbent loss at proposal caps "
             "and the matched Minorminer deadline. Compare losses only within the same target.",
             table(short[["method", "runs", "success", "seconds", "evaluations", *QUALITY]])]
    if sampled:
        lines += ["## Raw majority-decoded sampling", table(short[["method", *OUTCOMES]]),
                  "Energy is expressed in percent of twice the coefficient L1 norm. "
                  "Compare paired differences because offsets vary by problem."]
    cols = ["method", "control", "metric", "paired_runs", "only_method", "only_control",
            "instances", "wins", "losses", "gain", "lower", "upper", "holm_p"]
    lines += ["## Paired improvements",
              "Positive gains favour the first method. We average repeated searches within each base "
              "instance and give each family equal weight. Intervals are exploratory 95% bootstrap "
              "intervals within families. Holm-adjusted paired sign tests assess win frequency across "
              "non-tied instances, separately for each metric. Intervals on mean gains are unadjusted. "
              "The same networks recur across loads. All sampler outcomes are held out from search.",
              table(pairs[pairs.metric.isin(["R2", "energy_pct"]) & pairs.method.isin(focus)][cols])]
    cases.atomic(root / "report.md", "\n\n".join(lines))
    print(root / "report.md")


def run(profile, stage, workers, **cfg):
    if profile not in ("quick", "full") or stage not in ("search", "full", "report"):
        raise ValueError("Check profile and stage")
    if workers < 1 or not 0 < cfg["initial"] < cfg["budget"] or cfg["chain_cap"] > 16:
        raise ValueError("Check worker count, budgets and chain cap")
    root = OUTPUT / profile
    root.mkdir(parents=True, exist_ok=True)
    settings = root / "settings.json"
    digest = hashlib.sha256(PARAMS.read_bytes())
    for path in (Path(__file__), Path(cases.__file__), Path(comparison.__file__),
                 *(Path(__file__).resolve().parents[1] / f for f in ("r1_model.py", "r2_objectives.py", "r3_search.py"))):
        digest.update(path.read_bytes().rsplit(b'\nif __name__ == "__main__":', 1)[0])
    spec = dict(**cfg, profile=profile, fingerprint=digest.hexdigest())
    if settings.exists() and json.loads(settings.read_text()) != spec:
        raise ValueError("Settings or code changed. Use another OUTPUT to keep checkpoints separate.")
    cases.atomic(settings, json.dumps(spec, indent=2))
    jobs = []
    for case in problems(profile == "full"):
        for repeat in range(cfg["repeats"]):
            folder = root / f"{case['family']}_{case['size']}_{case['instance']}_{repeat}"
            folder.mkdir(exist_ok=True)
            jobs.append((folder, case, repeat, cfg))
    print(f"{len(jobs)} paired search jobs, {workers} workers", flush=True)
    remaining = [job for job in jobs if not (job[0] / "search.csv").exists()]
    if stage == "report" and remaining:
        raise ValueError("Resume the search first")
    cases.run_jobs(evaluate_job, remaining, workers)
    pending = [job for job in jobs if not (job[0] / "samples.csv").exists()]
    if pending:
        report(root, jobs, False)
    if stage == "full":
        layouts = sum(len(json.loads((job[0] / "layouts.json").read_text())) for job in pending)
        print(f"Remaining: {layouts} layouts, {layouts*cfg['seeds']*cfg['reads']:,} reads", flush=True)
        cases.run_jobs(sample_job, pending, workers)
    if stage == "full" or not pending:
        report(root, jobs, True)


if __name__ == "__main__":
    profile = "full"
    stage = "full"             # search, full (includes sampling), report
    parallel = True
    workers = 8
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    run(profile, stage, min(workers, available) if parallel else 1,
        initial=8, budget=64, chain_cap=8, width=6, branches=4, restarts=4,
        guide_steps=3, timeout=3., repeats=2, seeds=3, reads=100, sweeps=1000)
