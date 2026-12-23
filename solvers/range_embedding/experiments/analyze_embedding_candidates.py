"""Numerical analysis of the saved stage 1 and stage 2 data. No sampling.

Choose the saved experiment in the execution block at the bottom.
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "solvers.range_embedding.experiments"

import numpy as np
import pandas as pd

from .generate_embedding_candidates import (
    CD_DELTA, CD_ROOT, CD_STUDY, CD_WIDTHS, cd_panel, cd_programs, cd_rules, extend_chain,
    ARCHIVE, ROOT, SELECTOR_METRICS, STUDY, STUDY_WIDTHS, database, exchange_probes, experiments,
    get, profile_name, programmed_id, programming, score_tie, study_cases, study_scores, unpack,
)
from ..r2_objectives import ObjectiveValues
from ..r5_evaluation import Spectrum, benchmark, compare_objective


def flatten(record, prefix=""):
    """Keep scalar columns in CSVs. Full models and state histograms stay in SQLite."""
    row = {}
    for name, value in record.items():
        if name in ("counts", "corrected", "per_chain", "thresholds"):
            continue
        if isinstance(value, dict):
            row.update(flatten(value, prefix + name + "_"))
        elif not isinstance(value, list):
            row[prefix + name] = value
    return row


def program_rows(db, width):
    for key, bits, raw in db.execute("SELECT id,bits,stats FROM program WHERE bits=?", (width,)):
        yield dict(id=key, bits=bits, **flatten(json.loads(raw)))


def sampling_rows(db, selection):
    for key, bits, sigma, seed, raw in db.execute("SELECT id,bits,sigma,seed,stats FROM sample"):
        result = json.loads(raw)
        reasons = selection[key]
        for stage, group in zip(result["stages"], ("intact", "physical")):
            conditional = {}
            if group == "physical":
                for subset in ("unbroken_reads", "broken_reads"):
                    conditional.update(flatten(result[subset] or {}, subset + "_"))
            yield dict(id=key, bits=bits, sigma=sigma, seed=seed, stage=stage,
                       random_pool="random" in reasons, selection=",".join(reasons),
                       intact_reads_pct=result["intact_reads_pct"] if group == "physical" else None,
                       **conditional, **result[group])


def objective_report(frame, groups, outcomes):
    """Positive correlation means better scores predict better outcomes."""
    directions = {
        "range_peak_problem": True, "range_peak_physical": True, "range_scale_factor": False,
        "range_range_physical_normalized": True, "cuts_max_cut_ratio": True,
        "chains_max_load_ratio": True, "landscape_normalized_error": True,
        "landscape_relative_error": True, "landscape_shape_loss": True,
        "resolution_problem_erased_fraction": True,
    }
    rows = []
    for labels, block in frame.groupby(groups):
        for outcome, higher in outcomes.items():
            for metric, minimize in directions.items():
                valid = block[[metric, outcome]].dropna()
                if len(valid) < 2:
                    continue
                result = compare_objective(valid[metric], valid[outcome], minimize=minimize,
                                           higher_quality=higher)
                rows.append(dict(zip(groups, labels), metric=metric, outcome=outcome, **result))
    return pd.DataFrame(rows)


# Markdown reports use the same in-memory rows as the numerical exports.

def number(value):
    if pd.isna(value):
        return "—"
    return f"{value:.5g}" if isinstance(value, (float, np.floating)) else str(value)


def table(frame):
    if frame.empty:
        return "_No comparable observations._"
    header = " | ".join(map(str, frame.columns))
    rows = [" | ".join(map(number, row)) for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, " | ".join(["---"] * len(frame.columns)), *rows])


def intro(db, structures, candidates, recipes, timing):
    cfg = get(db, "config")
    data = get(db, "dispatch")
    feasible = np.asarray(data["feasible"])
    cost = np.asarray(data["cost"])
    best = np.where(feasible, cost, np.inf).argmin()
    critical = max(0., np.max((cost[best] - cost[~feasible]) / np.asarray(data["error"])[~feasible]**2))
    peak = candidates.range_peak_problem
    scale = candidates.range_scale_factor
    lines = [
        f"# Economic dispatch at {cfg['demand']:g} MW with {cfg.get('cost_model', 'quadratic')} costs",
        f"Generator capacities and prices are {cfg.get('generators', 'unrecorded')}.",
        f"Of {len(cost):,} configurations, {feasible.sum()} satisfy power balance. "
        f"An optimal dispatch is {data['mw'][best]} MW with cost **{cost[best]:,.3f}**. "
        f"The balance penalty is {cfg['penalty']:.6g}. The exact threshold is {critical:.6g}. "
        "A strict margin above the threshold separates the best feasible cost from every violating state.",
        "## 1. What actually varied?",
        f"{len(recipes):,} recipes produced **{len(candidates):,} distinct candidates** across "
        f"{len(structures)} layouts. A layout includes the mapping of logical spins to chains. "
        "The same physical chains can appear under several assignments.",
        table(structures.drop(columns=["heavy_edge"], errors="ignore")),
        f"The largest normalized problem term spans {peak.min():.6g} to {peak.max():.6g}. "
        f"The hardware scale spans {scale.min():.6g} to {scale.max():.6g}. "
        f"The ratio between the largest and smallest scales is {scale.max()/scale.min():.3f}.",
        table(candidates.groupby("topology").agg(
            candidates=("id", "size"), min_peak=("range_peak_problem", "min"),
            max_peak=("range_peak_problem", "max"), max_scale=("range_scale_factor", "max"),
            min_range=("range_range_physical_normalized", "min"),
            max_range=("range_range_physical_normalized", "max")).reset_index()),
        "The peak never changes. This experiment cannot test whether lowering it improves quality."
        if np.isclose(peak.min(), peak.max()) else
        "Peak variation is present. Compare the Ocean controls on the same chain set to isolate reassignment.",
        "The remaining largest term can limit scaling even after the heaviest interaction is split. "
        "The level column is the best normalized problem peak available from the site's multiplicities.",
        "## 2. How expensive are the objectives?",
        table(timing.groupby("objective")[["microseconds_per_candidate", "projected_seconds_100k"]]
              .mean().reset_index()),
        "Times average the measured layout medians. Projected times exclude candidate construction.",
        "## 3. Does a perfect optimizer still solve the original problem?",
        "Zero bits denotes continuous coefficients. Positive widths are synthetic uniform DAC grids. "
        "Rank counts strictly better states plus one. A retained optimum can share first place with incorrect "
        "states. Precision is the fraction of programmed minima that were originally optimal. "
        "Mean regret assumes a uniform choice among programmed minima, in original energy units.",
    ]
    return lines


def exact_section(lines, data, summary, bits, recipes):
    retained = data.exact_ground_recall.gt(0)
    infeasible = data.economy_feasible_ground_pct.eq(0)
    rank = data.exact_best_ground_rank
    econ = data.economy_feasible_correlation
    global_corr = data.landscape_landscape_correlation
    lines.extend([
        f"### {bits if bits else 'Continuous'}" + (" bits" if bits else ""),
        f"**{retained.sum():,} of {len(data):,}** candidates retain an original optimum. "
        f"The original optimum ranks between {rank.min()} and {rank.max()} with median {rank.median():g}. "
        f"{infeasible.sum():,} candidates have only infeasible programmed minima.",
        f"Mean whole-landscape correlation is {global_corr.mean():.5f}. "
        f"Among feasible states, {econ.lt(0).sum()} candidates reverse the overall cost trend "
        f"and {econ.isna().sum()} have undefined correlation. "
        f"Across candidates, {100*data.economy_feasible_reversals.mean():.2f}% of distinct cost pairs "
        f"reverse order and {100*data.economy_feasible_ties.mean():.2f}% become ties.",
    ])
    metrics = dict(keep=("exact_ground_recall", "mean"), precision=("exact_ground_precision", "mean"),
                   rank=("exact_best_ground_rank", "median"), regret=("exact_mean_ground_regret", "mean"),
                   top_recall=("exact_top_recall", "mean"), erased=("landscape_logical_erased", "mean"),
                   cost_corr=("economy_feasible_correlation", "mean"),
                   reversed=("economy_feasible_reversals", "mean"),
                   equilibrium_pct=("equilibrium_ground_pct", "mean"))
    if "exact_mean_flips" in data:
        metrics["flips"] = ("exact_mean_flips", "mean")
    lines.append(table(data.groupby("topology").agg(**metrics).reset_index()))
    if bits:
        preserved = data.landscape_logical_erased.eq(0)
        lines.append(f"**{(preserved & ~retained).sum():,} of {preserved.sum():,}** candidates with "
                     "no erased logical terms lose every original optimum.")
        if "corrections_couplers_changed" in data:
            clean = preserved & data.resolution_problem_erased.eq(0) & data.corrections_couplers_changed.eq(0)
            lines.append(f"Among candidates with all active problem terms surviving on physical sites "
                         f"and no group corrections, **{(clean & ~retained).sum():,} of {clean.sum():,}** "
                         "lose the optimum.")
            if (clean & ~retained).any():
                example = data.loc[clean & ~retained].sort_values("exact_best_ground_rank").iloc[0]
                lines.append(f"For example, {example.id} keeps all terms but ranks the original optimum "
                             f"{example.exact_best_ground_rank}. Its whole-landscape correlation "
                             f"is {example.landscape_landscape_correlation:.6f}.")
        mismatch = (global_corr > .95) & (econ < 0)
        lines.append(f"**{mismatch.sum()} candidates** exceed 0.95 whole-landscape correlation "
                     "while assigning lower energy to more expensive feasible dispatches on average "
                     "(negative cost correlation). These thresholds are descriptive.")
        lines.append("The two extremes below minimize and maximize economic reversals. "
                     "Each ID shows one allocation recipe. Other recipes may give the same Hamiltonian.")
        example = data.loc[[data.economy_feasible_reversals.idxmin(),
                            data.economy_feasible_reversals.idxmax()]].drop_duplicates("id")
        example = example.merge(recipes.drop_duplicates("id"), on=["id", "topology"])
        lines.append(table(example[["id", "topology", "fields", "couplers", "multiplier",
                                    "landscape_landscape_correlation", "economy_feasible_correlation",
                                    "economy_feasible_reversals", "exact_best_ground_rank"]]))
    for name, block in data.groupby("topology"):
        ocean_id = recipes.loc[(recipes.topology == name) & (recipes.fields == "ocean"), "id"].iloc[0]
        baseline = block[block.id == ocean_id].iloc[0]
        survives = block.landscape_logical_erased.eq(0)
        summary.append(dict(bits=bits, topology=name, candidates=len(block),
                            no_erasure=int(survives.sum()),
                            lost_without_erasure=int((survives & block.exact_ground_recall.eq(0)).sum()),
                            retained_pct=100 * block.exact_ground_recall.gt(0).mean(),
                            median_rank=block.exact_best_ground_rank.median(),
                            reversals_pct=100 * block.economy_feasible_reversals.mean(),
                            ocean_rank=baseline.exact_best_ground_rank,
                            ocean_scale=baseline.range_scale_factor,
                            ocean_peak=baseline.range_peak_problem,
                            ocean_reversals_pct=100 * baseline.economy_feasible_reversals))


def associations(frame, outcome):
    """Show the number of informative strata alongside the median correlation."""
    if frame.empty:
        return table(frame)
    view = frame[frame.outcome == outcome]
    return table(view.groupby("metric").agg(valid=("spearman", "count"),
                 median_rho=("spearman", "median"), mean_regret=("regret", "mean"),
                 mean_ties=("winners", "mean")).sort_values("median_rho", ascending=False).reset_index())


def sampling_section(lines, paired, reads, controls, results, sweep, moves, delta, setup):
    lines.extend([
        "## 5. What happens when chains can break?",
        f"{paired.id.nunique()} sampled candidates with complete seed blocks. "
        f"Each block uses {len(setup['seeds'])} seed(s), {setup['reads']} reads per seed "
        f"and {setup['sweeps']} sweeps per read. "
        "These averages include targeted candidates. They describe this selection only.",
        "S0 is the unembedded reference. S1 and S2 enforce intact chains with continuous and rounded "
        "coefficients respectively. S4 and S5 sample the corresponding physical models. "
        "Historical S3 and S6 add control errors. The logical versus physical difference includes "
        "changes to sampling dynamics as well as breaks.",
        "Good1 and Good10 count the percentage of all reads feasible and within 1% and 10% of "
        "optimal cost, respectively. Top refers to the "
        "lowest 1% of original energies, including boundary ties. Excess is in original energy units.",
    ])
    if not controls.empty:
        lines.append(table(controls[["seed", "ground_pct", "feasible_pct", "good10_pct", "mean_excess"]]))
    cond = ["bits", "sigma", "stage"]
    lines.append(table(paired.groupby(cond).agg(n=("id", "size"), ground_pct=("ground_pct", "mean"),
                       feasible_pct=("feasible_pct", "mean"), good1_pct=("good1_pct", "mean"),
                       good10_pct=("good10_pct", "mean"), top_pct=("top_pct", "mean"), intact_pct=("intact_reads_pct", "mean"),
                       excess=("mean_excess", "mean")).reset_index()))
    if "cost_regret_pct" in paired:
        costs = pooled_costs(paired, cond).reset_index()
        lines.extend([
            "### How often was a feasible read optimal, and what did the others cost?",
            "opt_given_feasible_pct is 100 times ground_reads divided by feasible_reads. "
            "This separates finding any feasible dispatch from choosing the cheapest one. "
            "A high conditional rate can still give very few hits overall.",
            "Cost regret is 100 times the excess over the cheapest feasible cost divided by the "
            "difference between the most and least expensive feasible costs. Zero is optimal. "
            "Regret and G1 output pool feasible reads only. A missing value means no feasible reads.",
            table(costs),
        ])
    # Isolate matched losses instead of subtracting differently sized stage pools.
    key = ["id", "bits", "sigma"]
    left = paired[paired.stage.isin(["S1", "S2", "S3"])]
    right = paired[paired.stage.isin(["S4", "S5", "S6"])]
    matched_reads = right.merge(left, on=key, suffixes=("", "_logical"), validate="one_to_one")
    lines.append("### Physical sampling versus enforced intact chains")
    for metric in ("good10_pct", "feasible_pct", "mean_excess"):
        matched_reads[metric + "_change"] = matched_reads[metric] - matched_reads[metric + "_logical"]
    lines.append("Physical minus logical, averaged over the same candidates. Rate changes are percentage points.")
    lines.append(table(matched_reads.groupby(cond).agg(
        pairs=("id", "size"), good10_change=("good10_pct_change", "mean"),
        feasibility_change=("feasible_pct_change", "mean"), excess_change=("mean_excess_change", "mean")
    ).reset_index()))
    lines.append("### Broken and unbroken physical reads")
    rows = []
    for labels, group in reads[reads.intact_reads_pct.notna()].groupby(cond):
        for subset in ("unbroken_reads", "broken_reads"):
            col = subset + "_reads"
            if col not in group:
                continue
            weights = group[col].fillna(0)
            if weights.sum():
                row = dict(zip(cond, labels), subset=subset, reads=int(weights.sum()))
                for metric in ("feasible_pct", "good10_pct", "mean_excess"):
                    row[metric] = np.average(group[subset + "_" + metric].fillna(0), weights=weights)
                rows.append(row)
    lines.extend([table(pd.DataFrame(rows)), "These rates pool individual reads, including any partial blocks. "
                  "Candidates with frequent breaks contribute more to the broken group."])
    for labels, block in paired[paired.stage.isin(["S5", "S6"])].groupby(cond):
        winners = block.loc[block.good10_pct == block.good10_pct.max()]
        lines.append(f"At {labels[0]} bits, sigma {labels[1]:g}, {labels[2]}, "
                     f"{len(winners)} of {len(block)} candidates share the best observed Good10 "
                     f"rate of {winners.good10_pct.iloc[0]:.2f}%. The first ID is {winners.id.iloc[0]}. "
                     "This is an in-sample maximum.")
    lines.append("### Matched strength sweeps")
    # Group recipes that give identical candidate sequences across the entire sweep.
    grid = sweep[sweep.intact_reads_pct.notna() & (sweep.fields != "ocean")]
    index = ["topology", "fields", "couplers", "split", *cond]
    sequences = grid.pivot(index=index, columns="multiplier", values="id").dropna()
    sequences = sequences.reset_index().drop_duplicates([*cond, *sequences.columns])
    matched = grid.merge(sequences[index], on=index)
    lines.append("Each row averages complete strength sweeps. Equivalent candidate sequences count once.")
    lines.append(table(matched.groupby([*cond, "multiplier"]).agg(n=("id", "size"),
                       intact_pct=("intact_reads_pct", "mean"), good10_pct=("good10_pct", "mean"),
                       feasible_pct=("feasible_pct", "mean"), excess=("mean_excess", "mean")).reset_index()))
    lines.append("### Physical placement at fixed strength and coefficient pieces")
    unique = moves[moves.intact_reads_pct.notna()].drop_duplicates(["base", "id", *cond])
    if not unique.empty:
        lines.append(table(unique.groupby(cond).agg(pairs=("id", "size"),
                           min_intact_change=("intact_reads_pct_delta", "min"),
                           max_intact_change=("intact_reads_pct_delta", "max"),
                           mean_good10_change=("good10_pct_delta", "mean")).reset_index()))
        example = unique.loc[unique.intact_reads_pct_delta.abs().idxmax()]
        keys = paired[(paired.stage == example.stage) & (paired.bits == example.bits)
                      & (paired.sigma == example.sigma) & paired.id.isin([example.base, example.id])]
        lines.append(f"Largest absolute intact-rate shift, in percentage points, at {example.stage}, "
                     f"width {example.bits}, sigma {example.sigma:g}. Base ID {example.base}. "
                     "This is a selected extreme. Check seed variation before drawing conclusions.")
        lines.append(table(keys[["id", "cuts_max_cut_ratio", "landscape_normalized_error",
                                 "exact_best_ground_rank", "intact_reads_pct", "good10_pct", "mean_excess"]]))
    else:
        lines.append("No completed distinct placement pairs.")
    lines.extend(["### Physical comparisons with Ocean",
                  "Mean percentage-point changes versus the same topology and condition, including the control.",
                  table(delta[delta.intact_reads_pct.notna()].groupby(cond).agg(
                      comparisons=("id", "size"), feasible=("feasible_pct_delta", "mean"),
                      good10=("good10_pct_delta", "mean"), intact=("intact_reads_pct_delta", "mean")
                  ).reset_index()),
                  "## 6. Which objectives predict physical dispatch quality?",
                  "Median within-layout correlations for Good10 on the complete random cohort, "
                  "or all candidates in exhaustive mode. A constant score or outcome gives no correlation. "
                  "A small cohort and rare successes can make rankings unstable.",
                  associations(results[results.stage.isin(["S4", "S5", "S6"])] if not results.empty else results,
                               "good10_pct")])


def scale_section(db, structures, lines, export):
    rows = [r for name in structures.topology for r in (get(db, f"scale_{name}") or [])]
    if not rows:
        return
    frame = pd.DataFrame(rows)
    group = ["topology", "rule", "bits"]
    baseline = frame[frame.fraction == 1][group + ["rank", "error", "reversals"]]
    frame = frame.merge(baseline, on=group, suffixes=("", "_full"), validate="many_to_one")
    frame["rank_better"] = frame["rank"] < frame.rank_full
    frame["rank_worse"] = frame["rank"] > frame.rank_full
    frame["error_lower"] = frame.error < frame.error_full
    frame["retained"] = frame["rank"] == 1
    export("scale_sweep", frame)
    lines.extend([
        "### Does using the maximum allowed scale always help?",
        "For each layout, the uniform, level and random allocations stay fixed at 1× UTC. "
        "Only the fraction of the maximum scale changes before rounding and group correction. "
        "These are exact logical comparisons. Each row counts rank improvements and losses against "
        "the same allocation at full scale. Smaller rank is better.",
        table(frame.groupby(["bits", "fraction"]).agg(
            n=("rule", "size"), lower_error=("error_lower", "sum"), better=("rank_better", "sum"),
            worse=("rank_worse", "sum"), retained=("retained", "sum"), median_rank=("rank", "median"),
            corrections=("corrections", "sum")).reset_index()),
        "Lowering the scale also changes the physical energy scale at a fixed temperature. "
        "This sweep tests rounding sensitivity only and makes no prediction about sampler performance.",
    ])
    if "programmed_gap" in frame:
        view = frame[(frame.topology == "standard") & (frame.rule == "level")]
        lines.extend([
            "For each width the competitor below is the lowest-energy nonoptimal state at full scale. "
            "It stays fixed throughout that sweep. Gaps are competitor minus target in original units. "
            "The margin instead uses the strongest competitor at each scale. Positive favors the target.",
            table(view[["bits", "fraction", "rival_mw", "true_gap", "programmed_gap", "margin", "rank",
                        "precision", "error"]]),
        ])


def fixed_strength_section(cohort, recipes, lines, export):
    """Separate precision changes from correlations driven by sweeping UTC."""
    if cohort.empty:
        return
    strength = recipes[["id", "multiplier"]].drop_duplicates()
    data = cohort[cohort.stage.isin(["S2", "S5"])].merge(strength, on="id")
    group = ["topology", "multiplier", "bits", "stage", "sigma"]
    minimize = ["exact_best_ground_rank", "economy_feasible_reversals", "landscape_normalized_error",
                "cuts_max_cut_ratio"]
    maximize = ["range_scale_factor", "exact_beta_gap", "exact_beta_margin", "equilibrium_ground_pct"]
    rows = []
    for labels, block in data.groupby(group):
        if len(block) < 3:
            continue
        for metric in minimize + maximize:
            if metric not in block:
                continue
            for outcome in ("ground_pct", "good1_pct", "good10_pct", "top_pct", "mean_excess"):
                comp = compare_objective(block[metric], block[outcome], minimize=metric in minimize,
                                         higher_quality=outcome != "mean_excess")
                rows.append(dict(zip(group, labels), metric=metric, outcome=outcome, **comp))
    if rows:
        scores = pd.DataFrame(rows)
        export("fixed_strength", scores)
        focus = scores[(scores.metric == "exact_best_ground_rank") & (scores.multiplier == 1.)]
        lines.extend([
            "### Does a better optimum rank predict useful reads at fixed strength?",
            "These comparisons use the random cohort or the full grid in exhaustive mode. "
            "The table gives median within-layout Spearman correlations at 1× UTC. "
            "Positive values favor a lower rank. A constant rank or outcome gives no correlation. "
            "The CSV includes other strengths, scale, cut, error and reversal scores.",
            table(focus.groupby(["bits", "stage", "outcome"]).agg(
                groups=("metric", "size"), valid=("spearman", "count"), rho=("spearman", "median")
            ).reset_index()),
        ])
        if "exact_beta_margin" in data:
            predictors = ["exact_best_ground_rank", "exact_beta_gap", "exact_beta_margin", "equilibrium_ground_pct"]
            hits = scores[(scores.multiplier == 1.) & (scores.outcome == "ground_pct")
                          & scores.metric.isin(predictors)]
            lines.extend([
                "### Does energy separation predict optimum hits better than rank?",
                "Positive correlations favor lower rank, larger signed gaps or more equilibrium mass "
                "on the original optimum. These diagnostics use the known answer. The comparison "
                "uses the same 1× UTC groups as above. Valid counts exclude constant observations.",
                table(hits.groupby(["bits", "stage", "metric"]).agg(
                    valid=("spearman", "count"), rho=("spearman", "median")).reset_index()),
            ])

    # Changing the DAC also changes physical bond rounding. Keep stage and candidate paired.
    keys = ["id", "topology", "multiplier", "stage", "sigma"]
    cols = ["exact_best_ground_rank", "ground_pct", "good1_pct", "good10_pct", "top_pct", "mean_excess",
            "intact_reads_pct"]
    lo, hi = [data[data.bits == b][keys + cols] for b in (8, 12)]
    pairs = hi.merge(lo, on=keys, suffixes=("", "_8"), validate="one_to_one")
    if pairs.empty:
        return
    for col in cols:
        pairs[col + "_change"] = pairs[col] - pairs[col + "_8"]
    change = pairs.exact_best_ground_rank_change
    pairs["rank_at_12"] = np.select([change < 0, change > 0], ["better", "worse"], default="tied")
    export("precision_pairs", pairs)
    lines.extend([
        "### What changes when the same allocation goes from 8 to 12 bits?",
        "Each difference is 12 minus 8 bits for one candidate at the same strength and sampler seeds. "
        "S2 enforces intact chains. S5 includes physical dynamics and re-rounded chain bonds. "
        "Rate differences are percentage points. Negative excess changes favor 12 bits.",
        table(pairs.groupby(["stage", "multiplier", "rank_at_12"]).agg(
            pairs=("id", "size"), ground=("ground_pct_change", "mean"), good1=("good1_pct_change", "mean"),
            good10=("good10_pct_change", "mean"), top=("top_pct_change", "mean"),
            excess=("mean_excess_change", "mean"), intact=("intact_reads_pct_change", "mean")).reset_index()),
    ])


def paired_effects(frame, keys, outcomes, seeds):
    """Summarize matched differences without treating spin reassignments as independent minors."""
    group = [*keys, "seed", "minor"]
    minor = frame.topology.str.replace(r"_m\d+$", "", regex=True)
    cells = frame.assign(minor=minor).groupby(group)[outcomes].mean().reset_index()
    first = seeds[:len(seeds) // 2]
    rows = []
    for labels, block in cells.groupby(keys):
        by_seed = block.groupby("seed")[outcomes].mean()
        by_minor = block.groupby("minor")[outcomes].mean()
        for metric in outcomes:
            values = by_seed[metric].dropna()
            minors = by_minor[metric].dropna()
            a = values.index.isin(first)
            rows.append(dict(zip(keys, labels), outcome=metric,
                             first=values[a].mean(), second=values[~a].mean(), mean=values.mean(),
                             seed_sd=values.std(), positive_seeds=(values > 1e-10).sum(), seeds=len(values),
                             positive_minors=(minors > 1e-10).sum(), minors=len(minors)))
    return pd.DataFrame(rows)


def replication_section(cohort, reads, recipes, setup, lines, export, summary):
    """Test a frozen candidate ranking on the second half of the sampling seeds."""
    seeds = setup["seeds"]
    if cohort.empty or len(seeds) < 2:
        return
    first = seeds[:len(seeds) // 2]
    keys = ["id", "bits", "stage", "sigma"]
    ids = recipes.loc[recipes.multiplier == 1., "id"]
    pool = cohort.loc[cohort.id.isin(ids) & cohort.stage.isin(["S2", "S5"]), keys + ["topology"]]
    if pool.empty:
        return
    metrics = ["ground_pct", "good1_pct", "feasible_pct", "intact_reads_pct"]
    data = reads[keys + ["seed", *metrics]].merge(pool, on=keys, validate="many_to_one")
    group = ["bits", "stage", "topology"]
    data["half"] = np.where(data.seed.isin(first), "first", "second")
    # Equal hit counts can differ in their last floating-point digits across seeds.
    halves = data.groupby([*group, "id", "half"])[metrics].mean().round(10).unstack("half")
    rows = []
    for labels, block in halves.groupby(level=group):
        for metric in metrics:
            values = block[metric].dropna()
            if len(values) < 2:
                continue
            a, b = values["first"], values["second"]
            result = compare_objective(a, b, minimize=False)
            rows.append(dict(zip(group, labels), outcome=metric, first_gain=a.max() - a.mean(),
                             second_gain=result["selected_quality"] - result["pool_mean"], **result))
    if not rows:
        return
    scores = pd.DataFrame(rows)
    scores["spearman"] = pd.to_numeric(scores["spearman"])
    scores["minor"] = scores.topology.str.replace(r"_m\d+$", "", regex=True)
    export("ranking_replication", scores)
    physical = scores[(scores.stage == "S5") & (scores.outcome == "ground_pct")]
    results = {(r.topology, r.bits): r for r in physical.itertuples()}
    for item in summary:
        row = results.get((item["topology"], item["bits"]))
        if row is not None:
            item.update(first_gain_pp=row.first_gain, second_gain_pp=row.second_gain,
                        repeat_rho=row.spearman)
    by = ["bits", "stage", "outcome"]
    gains = scores.groupby([*by, "minor"]).second_gain.mean().reset_index()
    view = scores.groupby(by).agg(layouts=("topology", "size"), valid=("spearman", "count"),
                                  median_rho=("spearman", "median"), first_pp=("first_gain", "mean"),
                                  second_pp=("second_gain", "mean"))
    view = view.join(gains.groupby(by).agg(positive_minors=("second_gain", lambda s: (s > 1e-10).sum()),
                                         minors=("minor", "size")))
    lines.extend([
        "### Do the same allocations win again?",
        f"At 1× UTC, rank candidates within each layout on seeds {first}. Evaluate those same winners "
        f"on seeds {seeds[len(first):]}. Each outcome selects its own winners, averaging ties. "
        "Gains are percentage points above that layout's pool mean in each half. The first gain "
        "includes selection bias. The second measures how much survives on fresh sampling seeds.",
        "Median rho compares the two rankings across layouts with variation in both halves. "
        "The positive_minors column counts chain sets with positive second-half gain after averaging "
        "their spin assignments. Both halves use the same layouts and candidate pool.",
        table(view.reset_index()),
    ])

    # Pair widths before averaging over candidates. All rows have complete seed blocks.
    changes = []
    index = ["topology", "id", "stage", "sigma", "seed"]
    for low, high in ((8, 12), (12, 16)):
        left, right = [data[data.bits == b].set_index(index)[metrics] for b in (low, high)]
        matched = right.index.intersection(left.index)
        if len(matched):
            diff = right.loc[matched] - left.loc[matched]
            changes.append(diff.reset_index().assign(widths=f"{low} to {high}"))
    if not changes:
        return
    deltas = pd.concat(changes, ignore_index=True)
    effects = paired_effects(deltas, ["widths", "stage"], metrics, seeds)
    effects = effects[effects.seeds > 0]
    export("precision_replication", effects)
    lines.extend([
        "### Do precision gains repeat across seeds and chain sets?",
        "Higher minus lower width in percentage points at 1× UTC, paired by candidate and seed. "
        "Each seed averages candidates and assignments within each minor, then weights minors equally. "
        "First and second use the same seed split as above. Seed SD describes variation across seeds "
        "on these fixed layouts. Positive counts exclude ties.",
        table(effects),
    ])


def held_out_layouts(scores, audits, lines, export):
    """Choose the load metric on other minors. Keep all reassignments of a minor together."""
    scores = scores.merge(audits[["cohort", "topology"]], on="cohort", validate="many_to_one")
    scores["minor"] = scores.topology.str.replace(r"_m\d+$", "", regex=True)
    # Give each minor equal weight, regardless of how many reassignments it supports.
    gains = scores.groupby(["bits", "minor", "metric", "outcome"]).gain.mean().unstack()
    tests = []
    for bits, block in gains.groupby(level="bits"):
        minors = block.index.get_level_values("minor").unique()
        if len(minors) < 2:
            continue
        for minor in minors:
            train = block.drop(index=minor, level="minor").groupby(level="metric").intact_reads_pct.mean()
            chosen = train.index[np.isclose(train, train.max(), rtol=0, atol=1e-10)]
            test = block.xs(minor, level="minor")
            gain = test[test.index.get_level_values("metric").isin(chosen)].mean()
            tests.append(dict(bits=bits, minor=minor, chosen=", ".join(chosen), **gain.to_dict()))
    if tests:
        frame = pd.DataFrame(tests)
        export("placement_transfer", frame)
        lines.extend([
            "### Does a score chosen on other embeddings transfer?",
            "Hold out one minor with all its spin assignments. Choose the score with the largest "
            "average intact-rate gain on the remaining minors at that width. Average tied scores. "
            "The table shows held-out gains over the shuffle mean in percentage points. "
            "All minors solve the same dispatch and use common seeds, so this is an exploratory check.",
            table(frame[["bits", "minor", "chosen", "intact_reads_pct", "ground_pct", "good1_pct", "good10_pct"]]),
        ])


def placement_section(db, setup, lines, export, summary):
    """Only complete panels enter estimates. Repeated seeds describe sampling variability."""
    if not get(db, "config").get("panel_bits"):
        return
    ids = ["cohort", "id"]
    models, local = [], []
    for cohort, key, raw in db.execute("SELECT cohort,id,stats FROM placement"):
        stats = json.loads(raw)
        models.append(dict(cohort=cohort, id=key, **flatten(stats)))
        for chain, scores in stats["per_chain"].items():
            local.append(dict(cohort=cohort, id=key, chain=chain, **scores))
    if not models:
        return
    models = pd.DataFrame(models)
    export("placement_models", models)
    audits = pd.DataFrame([get(db, f"panel_{c}") for c in sorted(models.cohort.unique())])
    runs, breaks = [], []
    for cohort, key, seed, raw in db.execute("SELECT cohort,id,seed,stats FROM placement_sample"):
        stats = json.loads(raw)
        runs.append(dict(cohort=cohort, id=key, seed=seed, **flatten(stats)))
        breaks.append(dict(cohort=cohort, id=key, **stats["per_chain"]))
    reads = pd.DataFrame(runs) if runs else pd.DataFrame(columns=[*ids, "seed"])
    expected = set(setup["seeds"]) if setup else set()
    audits["saved"] = audits.cohort.map(reads.groupby("cohort").size()).fillna(0).astype(int)
    audits["planned"] = (audits.accepted + 1) * len(expected)
    export("placement_audit", audits)
    lines.extend([
        "### Can physical placement matter with exactly the same logical problem?",
        "Each panel fixes the layout, 1× UTC bonds, scale, original and programmed pieces of every term, "
        "and all reconstructed programmed fields and couplers. Only their physical locations vary. "
        "The anchor is the first placement. Accepted counts exclude it and any duplicate programs. "
        "Changed counts cover rejected shuffles that would violate the controls.",
        table(audits[["cohort", "requested", "accepted", "duplicates", "changed", "saved", "planned"]]),
    ])
    if reads.empty:
        lines.append("No physical placement samples have been saved yet.")
        return
    # Keep mean_imbalance for the chain force score used to select placements.
    reads = reads.rename(columns={"mean_imbalance": "mean_dispatch_imbalance_mw"})
    export("placement_reads", reads)
    complete = reads.groupby(ids).seed.agg(lambda s: set(s) == expected).rename("complete")
    models = models.merge(complete.reset_index(), on=ids, how="left", validate="one_to_one")
    models = models[models.complete.isin([True]).groupby(models.cohort).transform("all")]
    means = reads.groupby(ids).mean(numeric_only=True).drop(columns="seed").reset_index()
    if "cost_regret_pct" in reads:
        costs = pooled_costs(reads, ids)
        means = means.drop(columns=["reads", *costs.columns], errors="ignore")
        means = means.merge(costs.reset_index(), on=ids, validate="one_to_one")
    means = models.merge(means, on=ids, suffixes=("", "_sampled"), validate="one_to_one")
    export("placement_means", means)
    pool = means[~means.anchor].copy()
    if pool.empty:
        lines.append("No complete panels with distinct shuffles yet.")
        return
    outcomes = ["intact_reads_pct", "ground_pct", "good1_pct", "good10_pct", "top_pct", "mean_excess"]
    metrics = [f"{s}_{m}" for s in ("mean", "max") for m in ("absolute", "rms", "imbalance")]
    comparisons, spreads, held_out = [], [], []
    for cohort, block in pool.groupby("cohort"):
        anchor = means[(means.cohort == cohort) & means.anchor].iloc[0]
        by_seed = reads[reads.cohort == cohort].set_index(["id", "seed"])[outcomes]
        by_seed = by_seed.drop(index=anchor.id, level="id")
        baseline = by_seed.groupby(level="seed").mean()
        # Select on intact rates from the other seeds to avoid rewarding a lucky sample.
        if len(expected) > 1 and len(block) > 1:
            for seed in sorted(expected):
                train = by_seed.drop(index=seed, level="seed").groupby(level="id").intact_reads_pct.mean()
                keep = train.round(10).nlargest(int(np.ceil(len(train) / 5)), keep="all").index
                test = by_seed.xs(seed, level="seed")
                change = test.loc[keep].mean() - test.mean()
                held_out.append(dict(cohort=cohort, bits=anchor.bits, seed=seed, selected=len(keep),
                                     candidates=len(train), **change.to_dict()))
        for outcome in outcomes:
            y = block[outcome]
            spreads.append(dict(cohort=cohort, outcome=outcome, anchor=anchor[outcome], average=y.mean(),
                                p10=y.quantile(.1), p90=y.quantile(.9), n=len(y)))
        for metric in metrics:
            chosen = block.loc[block[metric] == block[metric].min(), "id"]
            winners = by_seed.loc[by_seed.index.get_level_values("id").isin(chosen)]
            gains = winners.groupby(level="seed").mean() - baseline
            for outcome in outcomes:
                higher = outcome != "mean_excess"
                result = compare_objective(block[metric], block[outcome], higher_quality=higher)
                delta = gains[outcome] if higher else -gains[outcome]
                comparisons.append(dict(cohort=cohort, bits=anchor.bits, metric=metric, outcome=outcome,
                                        gain=delta.mean(), gain_sd=delta.std(), wins=int((delta > 1e-10).sum()),
                                        seeds=len(delta), **result))
    scores, spread = pd.DataFrame(comparisons), pd.DataFrame(spreads)
    export("placement_selection", scores)
    export("placement_spread", spread)
    lines.extend([
        "### How much do placements differ?",
        "P10 and P90 show the middle 80% of observed intact-read rates among distinct shuffles. "
        "They include sampling noise. The spread CSV also gives the dispatch outcomes.",
        table(spread[spread.outcome == "intact_reads_pct"].drop(columns="outcome")),
        "### Could a stability score choose a better placement?",
        "For each chain cut, absolute load sums magnitudes on the lighter side. RMS uses the smaller "
        "root mean square force with independent, unbiased neighboring spins. Imbalance uses half the "
        "RMS difference between the two forces. Each is divided by the programmed bond strength "
        "crossing the cut. We take the worst cut per chain and then the mean or maximum across "
        "multi-qubit chains. Lower scores are preferred.",
        "Each score selects the minimum from the shuffles alone, averaging ties. Gain compares "
        "the selected placements with the shuffle mean at the same seeds. Positive gains favor selection. "
        "The CSV reports gains by panel, seed variability and counts of seeds with positive gains. "
        "Constant scores or outcomes have undefined correlations.",
        table(scores[scores.outcome.isin(["intact_reads_pct", "good1_pct", "good10_pct"])].groupby(
            ["bits", "outcome", "metric"]).agg(valid=("spearman", "count"), rho=("spearman", "median"),
                gain_pp=("gain", "mean"), panels_better=("gain", lambda s: (s > 1e-10).sum()),
                panels=("gain", "size")).reset_index()),
    ])
    held_out_layouts(scores, audits, lines, export)
    if held_out:
        checks = pd.DataFrame(held_out)
        export("placement_holdout", checks)
        estimates = checks.groupby(["bits", "cohort"])[outcomes].mean().reset_index()
        estimates = estimates.merge(audits[["cohort", "topology"]], on="cohort", validate="one_to_one")
        for item in summary:
            subset = estimates[(estimates.bits == item["bits"]) & (estimates.topology == item["topology"])]
            if not subset.empty:
                item.update({"heldout_" + col: subset[col].mean() for col in outcomes})
        lines.extend([
            "### Do placements with fewer breaks still perform well on unseen seeds?",
            "For each held-out seed, choose the top fifth of shuffles by intact rate on the other seeds, "
            "including boundary ties. Compare their held-out performance with the entire shuffle pool. "
            "Values are selected minus pool, averaged over seeds within each panel and then over panels. "
            "Rate changes are percentage points. This checks reproducibility within a layout. "
            "It cannot isolate the causal effect of a break or establish transfer to new layouts.",
            table(estimates.groupby("bits")[outcomes].mean().reset_index()),
        ])
    if local:
        chain_rates = pd.DataFrame(breaks).groupby(ids).mean().reset_index().melt(
            id_vars=ids, var_name="chain", value_name="break_rate")
        chains = pd.DataFrame(local).merge(pool[ids + ["bits"]], on=ids).merge(chain_rates, on=ids + ["chain"])
        export("placement_chains", chains)
        tests = []
        for (cohort, bits, chain), group in chains.groupby(["cohort", "bits", "chain"]):
            for metric in ("absolute", "rms", "imbalance"):
                result = compare_objective(group[metric], group.break_rate, higher_quality=False)
                tests.append(dict(cohort=cohort, bits=bits, chain=chain, metric=metric, **result))
        if tests:
            tests = pd.DataFrame(tests)
            export("placement_chain_selection", tests)
            lines.extend([
                "### Does local load predict which chain breaks?",
                "Each correlation follows one logical chain across shuffles of a single panel. "
                "Positive correlations mean lower predicted load coincides with fewer breaks. "
                "Chains within a panel share reads and are dependent.",
                table(tests.groupby(["bits", "metric"]).agg(tests=("chain", "size"),
                      valid=("spearman", "count"), median_rho=("spearman", "median")).reset_index()),
            ])


def pooled_costs(frame, keys):
    """Sum hits before conditioning. The denominator is the number of feasible reads."""
    counts = frame[keys + ["feasible_reads"]].copy()
    if "total_reads" in frame:
        counts[["total_reads", "ground_reads"]] = frame[["total_reads", "ground_reads"]]
    else:
        counts["total_reads"] = frame.reads
        hits = (frame.reads * frame.ground_pct / 100).round().astype(int)
        if "ground_reads" in frame and frame.ground_reads.fillna(hits).ne(hits).any():
            raise ValueError("Saved optimum counts disagree with the hit rates")
        counts["ground_reads"] = hits  # Also supports earlier quick databases.
    if (counts.ground_reads > counts.feasible_reads).any() or (counts.feasible_reads > counts.total_reads).any():
        raise ValueError("Invalid optimum or feasible read count")
    cols = ["cost_regret_pct", "feasible_g1_mw"]
    weighted = frame[cols].astype(float).mul(frame.feasible_reads, axis=0)
    totals = counts.join(weighted).groupby(keys).sum()
    feasible = totals.feasible_reads.replace(0, np.nan)
    totals[cols] = totals[cols].div(feasible, axis=0)
    totals["opt_given_feasible_pct"] = 100 * totals.ground_reads / feasible
    return totals


def temperature_section(db, reads, programs, setup, lines, export, price_case=None):
    """Use the same recipes and seeds at every temperature, including the nominal runs."""
    nominal = get(db, "temperature_mk")
    temperatures = [nominal, *setup["temperatures"]]
    cols = ["id", "bits", "stage", "seed", "intact_reads_pct", "ground_pct", "target_pct", "rival_pct",
            "reads", "feasible_pct", "feasible_reads", "cost_regret_pct", "feasible_g1_mw"]
    base = reads[reads.id.isin(programs.id) & reads.bits.isin(setup["thermal_bits"])][cols]
    extra = []
    for key, bits, temperature, seed, raw in db.execute("SELECT * FROM thermal"):
        run = json.loads(raw)
        for stage, group in zip(run["stages"], ("intact", "physical")):
            extra.append(dict(id=key, bits=bits, stage=stage, seed=seed, temperature_mk=temperature,
                              beta=run["beta"], intact_reads_pct=run["intact_reads_pct"]
                              if group == "physical" else None, **run[group]))
    frame = base.assign(temperature_mk=nominal, beta=get(db, "beta"))
    if extra:
        frame = pd.concat([frame, pd.DataFrame(extra)[frame.columns]], ignore_index=True)
    if frame.empty:
        return pd.DataFrame()
    export("temperature_reads", frame)
    keys = ["id", "bits", "stage"]
    expected = len(temperatures) * len(setup["seeds"])
    if frame.duplicated(keys + ["temperature_mk", "seed"]).any():
        raise ValueError("Duplicate temperature or seed in the control sample")
    if not frame.temperature_mk.isin(temperatures).all() or not frame.seed.isin(setup["seeds"]).all():
        raise ValueError("Temperature controls do not match the configured conditions")
    frame = frame[frame.groupby(keys).seed.transform("size") == expected]
    if frame.empty:
        lines.append("Temperature controls are pending. Only complete comparisons enter the tables.")
        return pd.DataFrame()
    if price_case is not None:
        cols = [*keys, "temperature_mk", "seed", "target_pct", "rival_pct", "feasible_g1_mw"]
        labels = programs[["id", "bits", "topology", "rule"]]
        price_case["by_seed"] = frame[cols].merge(labels, on=["id", "bits"], validate="many_to_one")
    keys += ["temperature_mk", "beta"]
    metrics = ["intact_reads_pct", "ground_pct", "target_pct", "rival_pct", "feasible_pct"]
    means = frame.groupby(keys)[metrics].mean().join(pooled_costs(frame, keys)).reset_index()
    means = means.merge(programs, on=["id", "bits"], validate="many_to_one")
    means["beta_gap"] = means.exact_beta_gap * means.beta / get(db, "beta")
    means["beta_margin"] = means.exact_beta_margin * means.beta / get(db, "beta")
    means["preference_pp"] = means.target_pct - means.rival_pct
    if price_case is not None:
        price_case["samples"] = means
    export("temperature_controls", means)
    groups = ["bits", "stage", "temperature_mk"]
    view = means.groupby(groups).agg(n=("id", "size"), optimum=("ground_pct", "mean"),
        preferred_pp=("preference_pp", "mean"), feasible=("feasible_pct", "mean"),
        intact=("intact_reads_pct", "mean")).join(pooled_costs(means, groups))
    lines.extend([
        "### How sensitive are the same allocations to temperature?",
        f"The nominal temperature is {nominal:g} mK. Extra temperatures are sensitivity tests. "
        "These matched Ocean, level and random placements use 1× UTC. Each included candidate has "
        "all temperatures and seeds. S1 and S2 enforce intact chains. S4 and S5 sample physical chains.",
        "Preferred pp is the observed hit rate of the target minus the rival in percentage points. "
        "The control CSV also reports the signed programmed gap times inverse temperature. "
        "Positive values favor the target in an intact-chain equilibrium comparison. "
        "The sampler can behave differently because cooling also changes its annealing schedule.",
        table(view.reset_index()),
    ])
    return means


def switch_section(pair, switches, lines, folder):
    """Match by recipe and actual chain mapping across the two dispatch objectives."""
    stem = "price_switch" if pair == "narrow" else f"price_switch_{pair}"
    lines.append(f"## Does the model respond to the {pair} G1 price change?")
    if set(switches) != {"low", "high"}:
        lines.append("Both price cases must finish stage 1 for this comparison.")
        return
    low, high = switches["low"], switches["high"]
    if (low["mapping"] != high["mapping"] or low["penalty"] != high["penalty"]
            or low["target"] != high["rival"] or low["rival"] != high["target"]):
        raise ValueError("The two price cases do not share layouts, penalty and opposite target dispatches")
    keys = ["topology", "rule", "bits"]
    pairs = low["programs"].merge(high["programs"], on=keys, suffixes=("_low", "_high"),
                                  validate="one_to_one")
    if len(pairs) != len(low["programs"]) or len(pairs) != len(high["programs"]):
        raise ValueError("Missing matched price controls")
    pairs["identical"] = pairs.physical_id_low == pairs.physical_id_high
    pairs["both_correct"] = (pairs.exact_pair_gap_low > 1e-7) & (pairs.exact_pair_gap_high > 1e-7)
    pairs["both_unique"] = (pairs.exact_margin_low > 1e-7) & (pairs.exact_margin_high > 1e-7)
    if (pairs.identical & pairs.both_correct).any() or not pairs.loc[pairs.bits == 0, "both_correct"].all():
        raise ValueError("Inconsistent programmed energy gaps for the price controls")
    pairs.to_csv(folder / f"{stem}.csv", index=False)
    lines.extend([
        f"G1 changes from {low['price']:g} to {high['price']:g} with a common balance penalty of "
        f"{low['penalty']:.6g}. The target changes from {low['target']} to {high['target']} MW. "
        "Identical counts equal physical Hamiltonians ignoring offsets. Both correct requires each "
        "program to favor its own target over the other dispatch. Both unique requires a strict win "
        "against every competing state in each case.",
        table(pairs.groupby(["bits", "rule"]).agg(pairs=("topology", "size"),
              identical=("identical", "sum"), both_correct=("both_correct", "sum"),
              both_unique=("both_unique", "sum")).reset_index()),
    ])
    if low["samples"].empty or high["samples"].empty:
        return
    if low["setup"] != high["setup"]:
        raise ValueError("Use the same sampling settings for both price cases")
    runs = low["samples"].merge(high["samples"], on=keys + ["stage", "temperature_mk"],
                                suffixes=("_low", "_high"), validate="one_to_one")
    if runs.empty:
        return
    runs["g1_shift_mw"] = runs.feasible_g1_mw_low - runs.feasible_g1_mw_high
    runs["response_pp"] = (runs.preference_pp_low + runs.preference_pp_high) / 2
    runs.to_csv(folder / f"{stem}_sampling.csv", index=False)
    lines.extend([
        "Positive G1 shift means higher feasible G1 output when it costs less. Only pairs with feasible "
        "reads at both prices contribute to the shift. Response is the average target-minus-rival hit "
        "rate across the two prices, in percentage points. Each recipe gets equal weight.",
        table(runs.groupby(["bits", "stage", "temperature_mk"]).agg(pairs=("topology", "size"),
              valid=("g1_shift_mw", "count"), g1_shift_mw=("g1_shift_mw", "mean"),
              response_pp=("response_pp", "mean")).reset_index()),
    ])
    by = ["bits", "stage", "temperature_mk"]
    matched = low["by_seed"].merge(high["by_seed"], on=keys + ["stage", "temperature_mk", "seed"],
                                   suffixes=("_low", "_high"), validate="one_to_one")
    matched["g1_shift_mw"] = matched.feasible_g1_mw_low - matched.feasible_g1_mw_high
    matched["response_pp"] = (matched.target_pct_low - matched.rival_pct_low
                              + matched.target_pct_high - matched.rival_pct_high) / 2
    effects = paired_effects(matched, by, ["g1_shift_mw", "response_pp"], low["setup"]["seeds"])
    effects.to_csv(folder / f"{stem}_replication.csv", index=False)
    lines.extend([
        "### Does the price response repeat?",
        "First and second split the configured sampling seeds in order. Each seed averages matched "
        "controls within each physical minor, then weights minors equally. Only positive changes "
        "count as wins. The CSV also reports G1 shifts using seeds with feasible reads at both prices.",
        table(effects[effects.outcome == "response_pp"].drop(columns="outcome")),
    ])


def report(db, folder, echo=False, switches=None):
    if not get(db, "complete"):
        raise ValueError("Complete stage 1 first")
    folder.mkdir(exist_ok=True)

    def export(name, table):
        table.to_csv(folder / f"{name}.csv", index=False)

    recipes = pd.DataFrame([dict(id=k, **json.loads(r)) for r, k in db.execute("SELECT * FROM recipe")])
    export("recipes", recipes)
    structures = pd.DataFrame([dict(topology=t, **json.loads(s))
                               for t, s in db.execute("SELECT name,stats FROM topology")])
    export("topologies", structures)
    timing = pd.DataFrame([dict(topology=t, objective=name, **stats) for t in structures.topology
                           for name, stats in get(db, f"timing_{t}").items()])
    export("timing", timing)

    candidates = pd.DataFrame([dict(id=k, topology=t, **flatten(json.loads(s)))
                               for k, t, s in db.execute("SELECT id,topology,stats FROM candidate")])
    export("objectives", candidates)
    lines = intro(db, structures, candidates, recipes, timing)
    summary = []

    def finish():
        path = folder / "report.md"
        body = "\n\n".join(lines) + "\n"
        path.write_text(body, encoding="utf-8")
        if echo:
            print(body)
        print("Report", path)
        return pd.DataFrame(summary)

    # Keep only the sampled subset in memory between DAC conditions.
    selection = get(db, "selection") or {}
    control_ids = pd.DataFrame(get(db, "controls") or [])
    sampled, exact, controls_by_width = [], [], []
    groups = ["topology", "bits"]
    for bits in get(db, "config")["bits"]:
        programs = pd.DataFrame(program_rows(db, bits))
        export(f"programming_{bits}", programs)
        data = programs.merge(candidates, on="id", validate="many_to_one")
        exact_section(lines, data, summary, bits, recipes)
        if not control_ids.empty:
            cols = ["id", "bits", "physical_id", "exact_pair_gap", "exact_beta_gap", "exact_margin",
                    "exact_beta_margin", "exact_best_ground_rank", "exact_ground_precision"]
            controls_by_width.append(control_ids.merge(programs[cols], on="id", validate="many_to_one"))
        exact.append(objective_report(data, groups, {"exact_mean_ground_regret": False,
                                                     "exact_best_ground_rank": False,
                                                     "economy_feasible_reversals": False,
                                                     "equilibrium_ground_pct": True}))
        if selection:
            sampled.append(data[data.id.isin(selection)].copy())
    exact = pd.concat(exact, ignore_index=True)
    export("exact_selection", exact)
    quantized = exact[exact.bits > 0] if not exact.empty else exact
    lines.extend([
        "Flips count the mean Hamming distance to the nearest original optimum across programmed minima "
        "when available. Equilibrium assumes a Boltzmann distribution at the freeze-out temperature. "
        "It excludes broken chains.",
        "## 4. Which objectives help select a representation?",
        "Positive Spearman values favor the objective. Each correlation uses one layout and DAC width. "
        "Valid counts exclude constant scores or outcomes. Regret compares the mean quality of tied "
        "objective winners with the best candidate in that same group. The selection tables exclude "
        "continuous precision here.",
        "### Lower rank of the original optimum",
        associations(quantized, "exact_best_ground_rank"),
        "### Fewer economic reversals",
        associations(quantized, "economy_feasible_reversals"),
    ])

    scale_section(db, structures, lines, export)
    setup = get(db, "sampling")
    cfg = get(db, "config")
    switch = cfg.get("switch")
    price_case = None
    if controls_by_width:
        programs = pd.concat(controls_by_width, ignore_index=True)
        export("control_gaps", programs)
        dispatch = get(db, "dispatch")
        target, rival = (dispatch["mw"][dispatch[k]] for k in ("target", "rival"))
        label = "the optimum under the other G1 price" if switch else "a next-cheapest feasible dispatch"
        lines.extend([
            "### Can we estimate distinguishability before sampling?",
            f"The target is {target} MW. Its rival is {rival} MW, {label}. "
            "The control gaps CSV reports rival energy minus target energy, and the smallest margin "
            "against any nonoptimal state. Both are in original units. The beta columns multiply the "
            "programmed energy differences by inverse temperature. These are exact benchmark diagnostics "
            "using known solutions. A positive pair gap can coexist with a negative global margin.",
            table(programs.groupby(["bits", "rule"]).agg(n=("id", "size"),
                  favors_target=("exact_pair_gap", lambda x: (x > 1e-7).sum()),
                  ties=("exact_pair_gap", lambda x: (x.abs() <= 1e-7).sum()),
                  strict=("exact_margin", lambda x: (x > 1e-7).sum()),
                  median_beta_gap=("exact_beta_gap", "median")).reset_index()),
        ])
        if switch and switches is not None:
            pair = switches.setdefault(cfg.get("switch_pair", "narrow"), {})
            price_case = dict(programs=programs, target=target, rival=rival, penalty=cfg["penalty"],
                price=cfg["generators"][0][1], setup=setup, samples=pd.DataFrame(),
                mapping=dict(db.execute("SELECT name,embedding FROM topology")))
            pair[switch] = price_case
    placement_section(db, setup, lines, export, summary)
    export("overview", pd.DataFrame(summary))
    if not setup:
        lines.append("No sampling results yet. These findings concern programming fidelity only.")
        return finish()
    data = pd.concat(sampled, ignore_index=True)
    controls = pd.DataFrame([
        {"seed": seed, **flatten(record)}
        for seed in setup["seeds"] if (record := get(db, f"S0_{seed}")) is not None
    ])
    export("S0", controls)
    reads = pd.DataFrame(sampling_rows(db, selection))
    if reads.empty:
        lines.append("Sampling is configured but no completed pairs were saved.")
        return finish()
    if "good1_pct" not in reads:
        reads["good1_pct"] = np.nan  # Older archives only recorded Good10.
    if not reads.seed.isin(setup["seeds"]).all() or not reads.reads.eq(setup["reads"]).all():
        raise ValueError("Saved seeds or read counts differ from the sampling plan")
    export("sampling", reads)
    if controls_by_width:
        temperature_section(db, reads, programs, setup, lines, export, price_case)
    # Compare only completed seed blocks. Never treat seeds or aliases as new candidates.
    conditions = ["bits", "sigma", "stage"]
    metrics = ["ground_pct", "top_pct", "top5_pct", "mean_excess", "feasible_pct", "good1_pct",
               "good10_pct", "intact_reads_pct"]
    block = reads.groupby(["id", "random_pool", *conditions])
    means = block[metrics].mean()
    if "cost_regret_pct" in reads:
        means = means.join(pooled_costs(reads, ["id", "random_pool", *conditions]))
        metrics.extend(["cost_regret_pct", "opt_given_feasible_pct"])
    means["seeds"] = block.seed.nunique()
    means["ground_sd"] = block.ground_pct.std()
    means = means[means.seeds == len(setup["seeds"])].reset_index()
    if means.empty:
        lines.append("No complete seed blocks yet. The sampling CSV includes partial observations.")
        return finish()
    export("seed_means", means)
    paired = means.merge(data, on=["id", "bits"], validate="many_to_one")
    by = ["topology", *conditions]
    # A partially completed random subset is not representative of its full plan.
    mask = paired.random_pool if not setup["exhaustive"] else np.ones(len(paired), dtype=bool)
    cohort = paired[mask].copy()
    expected = candidates[candidates.id.isin([k for k, reasons in selection.items()
                                             if setup["exhaustive"] or "random" in reasons])]
    sizes = expected.groupby("topology").size()
    complete = cohort.groupby(by).id.transform("size") == cohort.topology.map(sizes)
    cohort = cohort[complete]
    results = objective_report(cohort, by, {"ground_pct": True, "good10_pct": True,
                                            "top_pct": True, "mean_excess": False})
    export("sample_selection", results)

    # Paired differences vs Ocean within the same embedding and condition.
    baselines = recipes[recipes.fields == "ocean"][["id", "topology"]]
    ocean = paired.merge(baselines, on=["id", "topology"])[by + metrics]
    delta = paired[["id", *by, *metrics]].merge(ocean, on=by, suffixes=("", "_ocean"),
                                                validate="many_to_one")
    for col in metrics:
        delta[col + "_delta"] = delta[col] - delta.pop(col + "_ocean")
    export("vs_ocean", delta)
    ocean_physical = ocean[ocean.intact_reads_pct.notna()]
    for item in summary:
        match = ocean_physical[(ocean_physical.bits == item["bits"]) &
                               (ocean_physical.topology == item["topology"]) & (ocean_physical.sigma == 0)]
        if len(match):
            item.update(ocean_good1=match.good1_pct.iloc[0], ocean_good10=match.good10_pct.iloc[0],
                        ocean_intact=match.intact_reads_pct.iloc[0],
                        ocean_feasible=match.feasible_pct.iloc[0])
    # Matched UTC sweeps. Keep the nominal allocation labels here, including
    # aliases. Use the deduplicated selection tables for population statistics.
    sweep = recipes[recipes.placement == "base"].merge(means, on="id")
    export("strength_sweep", sweep)
    # Placement contrasts hold the split, strength and topology fixed.
    match = ["topology", "fields", "couplers", "split", "multiplier"]
    base = recipes[recipes.placement == "base"][match + ["id"]].rename(columns={"id": "base"})
    moves = recipes[recipes.placement != "base"].merge(base, on=match, validate="many_to_one")
    moves = moves[moves.id != moves.base].merge(means, on="id")
    control = means.rename(columns={"id": "base"})[["base", *conditions, *metrics]]
    moves = moves.merge(control, on=["base", *conditions], suffixes=("", "_base"))
    for col in metrics:
        moves[col + "_delta"] = moves[col] - moves.pop(col + "_base")
    export("placement_pairs", moves)
    sampling_section(lines, paired, reads, controls, results, sweep, moves, delta, setup)
    if get(db, "config").get("panel_bits"):
        fixed_strength_section(cohort, recipes, lines, export)
        replication_section(cohort, reads, recipes, setup, lines, export, summary)
    export("overview", pd.DataFrame(summary))
    lines.extend(["## 7. Limits on interpretation",
                  "A cut ratio below one certifies ideal ground-state chain integrity under the conservative "
                  "bound. It does not guarantee intact finite-temperature reads. DAC width is an experimental "
                  "setting. The sampler is classical simulated annealing. These results describe this dispatch "
                  "and selection. Layouts reused across cases and spin reassignments are dependent observations."])
    return finish()


def compare_cases(frames, folder, switches=None):
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(folder / "cases.csv", index=False)
    lines = ["# Dispatch benchmark overview",
             "Each row averages distinct candidates within one layout before averaging across layouts. "
             "The retained percentage counts representations keeping at least one original optimum. "
             "The no-erasure counts sum candidates retaining all logical terms and the subset losing "
             "the original optimum anyway. Width 0 is continuous. Each price pair shares one calibrated "
             "penalty. The penalty can differ between pairs and across other dispatch cases.",
             table(combined.groupby(["case", "penalty", "bits"]).agg(
                 layouts=("topology", "size"), keep_pct=("retained_pct", "mean"),
                 no_erasure=("no_erasure", "sum"), lost_despite_survival=("lost_without_erasure", "sum"),
                 mean_median_rank=("median_rank", "mean"), reversals_pct=("reversals_pct", "mean"),
                 ocean_reversals_pct=("ocean_reversals_pct", "mean")).reset_index())]
    if "second_gain_pp" in combined:
        physical = combined.dropna(subset=["second_gain_pp"]).copy()
        physical["minor"] = physical.topology.str.replace(r"_m\d+$", "", regex=True)
        by = ["case", "bits"]
        gains = physical.groupby([*by, "minor"])[["first_gain_pp", "second_gain_pp"]].mean().reset_index()
        lines.extend([
            "## Do physical optimum hits improve on fresh seeds?",
            "At 1× UTC, pick the highest optimum hit rate within each layout on the first half of "
            "the seeds, averaging ties. Compare the same winners to the pool on the remaining seeds. "
            "The two gains are percentage points above the pool in each half. Each physical minor "
            "gets equal weight after averaging its spin assignments. The case reports include "
            "the ranking correlations, feasibility and precision comparisons.",
            table(gains.groupby(by).agg(first_pp=("first_gain_pp", "mean"),
                second_pp=("second_gain_pp", "mean"), positive_minors=("second_gain_pp", lambda s: (s > 1e-10).sum()),
                minors=("minor", "size")).reset_index()),
        ])
    lines.extend(["## Does moving the largest interaction help?",
                  "These comparisons use the Ocean allocation and the same physical chains. "
                  "Changing a spin assignment can also change other interactions. Scale gain is relative "
                  "to the parent assignment. Negative reversal changes favor reassignment."])
    if "ocean_good10" in combined:
        lines.extend(["### Physical sampling of the Ocean controls",
                      "Rates use only completed seed blocks with control errors disabled.",
                      table(combined.dropna(subset=["ocean_good10"]).groupby(["case", "bits"]).agg(
                          n=("topology", "size"), intact_pct=("ocean_intact", "mean"),
                          feasible_pct=("ocean_feasible", "mean"), good1_pct=("ocean_good1", "mean"),
                          good10_pct=("ocean_good10", "mean")
                      ).reset_index())])
    data = combined.copy()
    data["parent"] = data.topology.str.replace(r"_m\d+$", "", regex=True)
    parent = data[data.parent == data.topology]
    moves = data[data.parent != data.topology].merge(parent, on=["case", "parent", "bits"],
                                                     suffixes=("", "_base"))
    if not moves.empty:
        moves["scale_gain"] = moves.ocean_scale / moves.ocean_scale_base
        moves["rank_change"] = moves.ocean_rank - moves.ocean_rank_base
        moves["reversal_change"] = moves.ocean_reversals_pct - moves.ocean_reversals_pct_base
        if "ocean_good10" in moves:
            moves["good10_change"] = moves.ocean_good10 - moves.ocean_good10_base
            moves["intact_change"] = moves.ocean_intact - moves.ocean_intact_base
            physical = moves.dropna(subset=["good10_change"])
            lines.extend(["### Paired reassignments after physical sampling",
                          "Changes are measured in percentage points relative to each parent layout.",
                          table(physical.groupby(["case", "bits"]).agg(
                              pairs=("parent", "size"), mean_good10_change=("good10_change", "mean"),
                              mean_intact_change=("intact_change", "mean")).reset_index())])
        lines.append("### Paired reassignments before sampling")
        moves.to_csv(folder / "reassignments.csv", index=False)
        lines.append(table(moves.groupby(["case", "bits"]).agg(
            pairs=("parent", "size"), min_gain=("scale_gain", "min"), max_gain=("scale_gain", "max"),
            mean_rank_change=("rank_change", "mean"), mean_reversal_change=("reversal_change", "mean")
        ).reset_index()))
    else:
        lines.append("No matched reassignments were available.")
    if "heldout_intact_reads_pct" in combined:
        held = combined.dropna(subset=["heldout_intact_reads_pct"])
        lines.extend(["## Does selecting for fewer breaks help on unseen seeds?",
                      "Each layout averages complete placement panels. Rates show percentage-point "
                      "changes against the shuffle mean, holding the programmed logical problem fixed. "
                      "The case reports describe selection and the individual chain scores.",
                      table(held.groupby(["case", "bits"]).agg(
                          layouts=("topology", "size"), intact=("heldout_intact_reads_pct", "mean"),
                          optimum=("heldout_ground_pct", "mean"), good1=("heldout_good1_pct", "mean"),
                          good10=("heldout_good10_pct", "mean"), excess=("heldout_mean_excess", "mean")
                      ).reset_index())])
    for pair, cases in (switches or {}).items():
        switch_section(pair, cases, lines, folder)
    (folder / "overview.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


# Research Question A. Evaluate scores separately from the ground truth used to grade them.

PREDICTORS = {
    "dynamic_range": True, "physical_peak": True, "scale": False, "erased": True, "error": True,
    "flip_rms": True, "flip_worst": True, "exchange_rms": True, "exchange_worst": True,
    "exchange_mean": True, "strict_beta_min": False, "lost_strict": True,
    "max_absolute": True, "max_rms": True, "mean_rms": True, "max_imbalance": True,
}


def study_ranks(frame, outcomes):
    """Each distinct candidate enters once per layout and width. Avoid ranking numerical noise."""
    rows = []
    for (layout, bits), block in frame.groupby(["topology", "bits"]):
        for score, minimize in PREDICTORS.items():
            for name, higher in outcomes.items():
                values = block[[score, name]].dropna().to_numpy(dtype=float)
                if len(values) < 2:
                    continue
                x, y = values.T
                best = x.min() if minimize else x.max()
                x = np.where(score_tie(x, best), best, x)
                if np.ptp(x) < 1e-10 or np.ptp(y) < 1e-10:
                    continue
                result = compare_objective(x, y, minimize=minimize, higher_quality=higher)
                rows.append(dict(topology=layout, bits=bits, score=score, outcome=name, **result))
    return pd.DataFrame(rows)


def rank_summary(ranks):
    if ranks.empty:
        return pd.DataFrame()
    return ranks.groupby(["bits", "outcome", "score"]).agg(
        layouts=("topology", "size"), rho=("spearman", "median"),
        ties=("winners", "mean"), regret=("regret", "mean")).reset_index()


def study_programs(db):
    """Recover scores, outcome labels and the individual chain loads for each Hamiltonian."""
    programmes, chain_rows = [], []
    for key, layout, stats, bits, raw in db.execute("""
            SELECT c.id,c.topology,c.stats,p.bits,p.stats FROM candidate c JOIN program p ON p.id=c.id
            ORDER BY c.topology,p.bits,c.id"""):
        ideal, row = json.loads(stats), json.loads(raw)
        scores = row["scores"]
        for v, load in scores["per_chain"].items():
            chain_rows.append(dict(id=key, bits=bits, variable=int(v), topology=layout,
                                   strength=ideal["strengths"][v][0], **load))
        programmes.append(dict(id=key, topology=layout, bits=bits, physical_id=row["physical_id"],
                               dynamic_range=ideal["range"]["range_physical_normalized"],
                               physical_peak=ideal["range"]["peak_physical"],
                               **flatten(scores), **flatten(row["exact"], "exact_"),
                               **flatten(row["equilibrium"], "eq_")))
    return pd.DataFrame(programmes), pd.DataFrame(chain_rows)


def pooled_groups(frame, keys):
    """Pool actual denominators, especially when few physical reads have intact chains."""
    groups = frame.groupby(keys, sort=True)
    totals = groups[["reads", "ground_reads", "top_reads"]].sum()
    for rate in ("ground", "top"):
        totals[rate + "_pct"] = 100 * totals[rate + "_reads"] / totals.reads.replace(0, np.nan)
    for column in ("intact_pct", "tie_pct", "final_intact_pct", "changed_pct", "extra_accept_pct", "swap_accept_pct"):
        if column in frame:
            totals[column] = groups[column].mean()
    for column in ("mean_excess", "good10_pct", "feasible_pct", "eq_ground_pct", "eq_top_pct"):
        if column in frame:
            weighted = frame.assign(weighted=frame[column] * frame.reads)
            totals[column] = weighted.groupby(keys).weighted.sum() / totals.reads.replace(0, np.nan)
    if "reoriented" in frame:
        totals["reoriented_pct"] = 100 * groups.reoriented.sum() / groups.intact_endpoints.sum().replace(0, np.nan)
    return totals.reset_index()


def trial_frames(db):
    rows, chains = [], []
    for key, bits, mode, seed, raw in db.execute("SELECT id,bits,mode,seed,stats FROM trial"):
        trial = json.loads(raw)
        common = dict(id=key, bits=bits, mode=mode, seed=seed, intact_pct=trial["intact_pct"],
                      tie_pct=trial["tie_pct"], sampler_seed=trial["sampler_seed"])
        for group, scores in trial["groups"].items():
            rows.append(dict(**common, group=group, **flatten(scores)))
        if mode == "main":
            for v, rate in trial["breaks"].items():
                chains.append(dict(id=key, bits=bits, variable=int(v), seed=seed, break_pct=100 * rate))
    return pd.DataFrame(rows), pd.DataFrame(chains)


def study_effects(main, audit):
    """Matched differences. Keep layout, width and seed fixed in every comparison."""
    rows = []
    def contrast(label, left, right, keys):
        paired = left.merge(right, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
        if len(paired) != len(left) or len(left) != len(right):
            raise ValueError(f"Missing matched controls for {label}")
        out = paired[keys].copy()
        out["contrast"] = label
        out["same_id"] = paired["id_a"] == paired["id_b"]
        out["winners"] = paired["winners_a"]
        for metric in ("ground_pct", "top_pct", "mean_excess", "intact_pct", "good10_pct", "feasible_pct",
                       "scale", "dynamic_range", "error", "exchange_rms", "max_rms", "max_absolute",
                       "exact_best_ground_rank", "exact_beta_margin", "eq_ground_pct"):
            if metric + "_a" in paired:
                out["delta_" + metric] = paired[metric + "_a"] - paired[metric + "_b"]
        rows.append(out)

    keys = ["topology", "bits", "seed"]
    majority = main[main.group == "majority"]
    for selector, block in majority.groupby("selector"):
        contrast(f"{selector} local - UTC", block[block.policy == "local"], block[block.policy == "utc"], keys)
        if selector != "ocean":
            for policy in ("utc", "local"):
                contrast(f"{selector} - ocean ({policy})", block[block.policy == policy],
                         majority[(majority.selector == "ocean") & (majority.policy == policy)], keys)
    for policy, block in main[main.selector == "ocean"].groupby("policy"):
        contrast(f"fair ties - majority ({policy})", block[block.group == "fair_ties"],
                 block[block.group == "majority"], keys)
    for policy, block in audit.groupby("policy"):
        base = block[block["mode"] == "baseline"].copy()
        base["intact_pct"] = base.final_intact_pct.fillna(base.intact_pct)
        contrast(f"mixed - single tail ({policy})", base[base.group == "mixed_tail"],
                 base[base.group == "single_tail"], keys)
        for mode in sorted(set(block["mode"]) - {"baseline"}):
            contrast(f"{mode} - baseline ({policy})", block[(block["mode"] == mode) & (block.group == "majority")],
                     base[base.group == "majority"], keys)
    return pd.concat(rows, ignore_index=True)


def effect_summary(effects):
    rates = [c for c in effects if c.startswith("delta_")]
    by_seed = effects.groupby(["contrast", "bits", "seed"])[rates].mean().reset_index()
    summary = by_seed.groupby(["contrast", "bits"])[rates].mean()
    by_seed["positive"] = by_seed.delta_ground_pct > 0
    summary["wins"] = by_seed.groupby(["contrast", "bits"]).positive.sum()
    summary["seeds"] = by_seed.groupby(["contrast", "bits"]).size()
    summary["sd_pp"] = by_seed.groupby(["contrast", "bits"]).delta_ground_pct.std()
    summary["layouts"] = effects.groupby(["contrast", "bits"]).topology.nunique()
    tied = effects[effects.winners > 1].groupby(["contrast", "bits"]).topology.nunique()
    summary["tied_layouts"] = tied.reindex(summary.index, fill_value=0)
    return summary.reset_index()


def study_report(db, folder, echo=False):
    cfg = get(db, "config")
    folder.mkdir(parents=True, exist_ok=True)

    def export(name, frame):
        frame.to_csv(folder / f"{name}.csv", index=False)
        return frame

    layouts = export("layouts", pd.DataFrame([dict(topology=n, **json.loads(raw))
                      for n, raw in db.execute("SELECT name,stats FROM topology")]))
    export("recipes", pd.DataFrame([dict(id=k, **json.loads(raw))
           for raw, k in db.execute("SELECT recipe,id FROM recipe")]))
    selection = pd.DataFrame(get(db, "panel"))
    validation = selection.selector == "cohort"
    cohort = export("cohort", selection.loc[validation, ["topology", "allocation", "policy", "id"]])
    panel = export("selected", selection[~validation])
    costs = export("score_costs", pd.DataFrame([dict(score=k, **v) for k, v in get(db, "score_costs").items()]))
    programs, chains = study_programs(db)
    programs["validation"] = programs.id.isin(cohort.id)
    export("programs", programs)
    export("chain_loads", chains)
    export("exchange_probes", pd.DataFrame(get(db, "probes"), columns=["i", "j"]))
    ranks = export("exact_ranks", study_ranks(programs, {"exact_best_ground_rank": False,
                   "exact_mean_ground_regret": False, "exact_top_recall": True, "eq_ground_pct": True}))
    correlations = export("exact_correlations", rank_summary(ranks))
    programs["kept"] = programs.exact_best_ground_rank == 1
    programs["strict"] = programs.exact_beta_margin > get(db, "beta") * programs.scale * 1e-7
    programs["lost_without_erasure"] = ~programs.kept & (programs.erased == 0) & (programs.corrections == 0)
    exact = export("exact_summary", programs.groupby("bits").agg(
        candidates=("id", "size"), distinct_programs=("physical_id", "nunique"), retained=("kept", "sum"),
        strict=("strict", "sum"), lost_without_erasure=("lost_without_erasure", "sum"),
        median_rank=("exact_best_ground_rank", "median"), median_beta_margin=("exact_beta_margin", "median"),
        median_exchange_rms=("exchange_rms", "median"), median_cut=("max_rms", "median")).reset_index())
    data = get(db, "data")
    ref = Spectrum(unpack(get(db, "logical"), data["labels"]), atol=1e-7)
    winners = ref.states[ref.ground]
    first = int(np.flatnonzero(ref.ground)[0])
    optimum = f"The original ground set contains {len(winners)} state(s). First spin pattern {winners[0].tolist()}."
    if "cost" in data:
        optimum += f" The first optimal dispatch is {data['mw'][first]} MW at cost {data['cost'][first]:.5g}."
    if "reward" in data:
        optimum += f" Maximum independent-set weight is {data['reward'][first]:.5g}."
    lines = [f"# Research Question A | {cfg['case']}",
             f"{len(ref.labels)} spins in order {ref.labels}. {optimum}",
             f"{len(layouts)} layouts, {programs.id.nunique()} distinct candidates, "
             f"{panel.id.nunique()} selected, {cohort.id.nunique()} UTC validation candidates. "
             f"Nominal temperature {get(db, 'temperature_mk'):g} mK, "
             f"freeze fraction {cfg['freeze_s']}, beta {get(db, 'beta'):.5g}. DAC widths are synthetic.",
             "## Does programming preserve the original optimum?",
             "Retained allows ties. Strict requires a positive margin above numerical tolerance over all "
             "original nonoptima. Lost without erasure also excludes group corrections. Width 0 is continuous.",
             table(exact),
             "## Which coefficient scores predict better programming?",
             "Positive Spearman correlations favor the proposed score. Each layout contributes one correlation "
             "per width when both quantities vary. The CSV includes top-set recall, regret, rank and equilibrium. "
             "A signed gap against a known rival and the exact margin are evaluation outcomes only.",
             "Exchange RMS is the largest RMS gap error among pairs with similar external couplings. "
             "The RMS averages free spins uniformly and can include infeasible states. Strict probes have "
             "the same strict preference in all original contexts. Lost strict counts possible ties or reversals.",
             table(correlations[correlations.outcome == "exact_best_ground_rank"] if not correlations.empty else correlations),
             "## What does scoring cost?",
             "Median timings on four random candidates from one layout, including programming when required. "
             "The 100k column is a linear projection. All move errors includes both flips and exchanges.",
             table(costs),
             "## How were the samples selected?",
             f"Selectors use UTC at {cfg['screen_bits']} bits and keep the same allocation across widths and "
             "chain policies. Ocean and the first random draw are controls. Scale maximizes the programming factor. "
             "Dynamic range minimizes the normalized physical range including bonds. Exchange minimizes worst "
             "exchange RMS. Stability and max_absolute minimize the largest programmed RMS and absolute cut loads, "
             "respectively. Joint minimizes exchange error in the more stable half, including cutoff ties. "
             "Local redistributes chain strength while preserving total absolute bond weight.",
             "Eligible and winners count distinct UTC candidates. A seeded random order per layout resolves ties "
             "within relative tolerance 1e-12 and absolute tolerance 1e-15. Each selector samples one winner. "
             "Shared IDs reuse reads. selected.csv lists all tied allocations and their best score.",
             table(panel[panel.policy == "utc"][["topology", "selector", "allocation", "eligible", "winners"]]),
             f"Each layout also has {cfg['cohort_size']} independent random UTC draws excluded from selection. "
             "The exact tables cover all candidates. Physical rankings separate the validation draws from the panel."]
    if cfg["profile"] == "quick":
        lines.insert(1, "**Smoke test only. Use the long profile for comparisons.**")
    if cfg["case"] == "anchor12":
        lines.insert(1, "This reuses the archived 450 MW minor_6_m2 layout. It is a diagnostic control.")
    setup = get(db, "sampling")
    completed = db.execute("SELECT count(*) FROM trial").fetchone()[0] if setup else 0
    expected = get(db, "expected_trials")
    result = dict(case=cfg["case"], layouts=len(layouts), spins=len(ref.labels), selected=panel.id.nunique(),
                  validation=cohort.id.nunique(), completed=completed, expected=expected)
    summary = cohort_summary = None
    if not setup or not expected or completed != expected:
        lines.append(f"Stage 2 incomplete ({completed} saved). Only exact comparisons are available.")
    else:
        trials, breaks = trial_frames(db)
        export("trials", trials)
        export("chain_breaks", breaks.merge(chains, on=["id", "bits", "variable"], validate="many_to_one"))
        trials = trials.merge(programs, on=["id", "bits"], validate="many_to_one")
        main = trials[trials["mode"] == "main"]
        audit = trials[trials["mode"] != "main"]
        # Average seeds before scoring. Each ID enters its cohort once, even with selector aliases.
        outcomes = {k: k != "mean_excess" for k in ("ground_pct", "top_pct", "mean_excess", "intact_pct",
                                                    "feasible_pct", "good10_pct") if k in main}
        means = main[main.group == "majority"].groupby(["id", "bits"])[list(outcomes)].mean().reset_index()
        sampled = means.merge(programs, on=["id", "bits"], validate="one_to_one")

        def correlations_for(prefix, ids):
            rows = export(prefix + "_means", sampled[sampled.id.isin(ids)])
            ranks = export(prefix + "_ranks", study_ranks(rows, outcomes))
            return export(prefix + "_correlations", rank_summary(ranks))

        cohort_summary = correlations_for("cohort", cohort.id)
        sample_summary = correlations_for("sample", panel.id)
        main = main.merge(panel, on=["id", "topology"], validate="many_to_many")
        audit = audit.merge(panel[panel.selector == "ocean"], on=["id", "topology"], validate="many_to_many")
        assert len(main) == len(panel) * len(setup["widths"]) * len(setup["seeds"]) * 5
        scores = export("sampling", pooled_groups(main, ["bits", "selector", "policy", "group"]))
        effects = export("paired_effects", study_effects(main, audit))
        summary = export("effects_summary", effect_summary(effects))
        check = export("sampler_audit", pooled_groups(audit, ["policy", "mode", "group"]))
        baseline = scores[(scores.selector == "ocean") & (scores.policy == "utc") & (scores.bits == 16)]
        if not baseline.empty:
            control = baseline.set_index("group")
            direct, logical, intact = (control.loc[g] for g in ("majority", "logical", "unbroken"))
            lines.insert(2, f"**16-bit Ocean control.** Logical sampling hit the original optimum on "
                         f"{logical.ground_pct:.4g}% of reads. Physical sampling hit it on "
                         f"{direct.ground_pct:.4g}%. Among {int(intact.reads):,} intact reads, "
                         f"{int(intact.ground_reads):,} hit the optimum ({number(intact.ground_pct)}%). "
                         f"Intact-chain equilibrium predicts {number(intact.eq_ground_pct)}%.")
        controls = scores[(scores.selector == "ocean") & scores.group.isin(["logical", "majority", "unbroken", "fair_ties"])]
        main_cols = ["bits", "selector", "policy", "reads", "ground_pct", "top_pct", "mean_excess", "intact_pct"]
        main_cols += [c for c in ("feasible_pct", "good10_pct") if c in scores]
        lines.extend([
            "## What reaches the physical sampler?",
            f"{setup['reads']} reads per seed, {len(setup['seeds'])} seeds, {setup['sweeps']} sweeps. "
            "Ground and top are percentages of reads in the original optimum and best 1% of states with ties. "
            "Good10 requires feasibility within 10% of the best cost or reward. It is omitted for unconstrained Ising.",
            table(scores[scores.group == "majority"][main_cols]),
            "## Do chains or tie decisions change the answer?",
            "Logical samples come from the collapsed programmed model. Majority uses +1 for ties. "
            "Fair ties reuses exactly those reads. Unbroken conditions on intact final chains. "
            "The equilibrium column is the theoretical intact-chain rate. Intact and tie rates describe "
            "the source physical run. Counts pool actual denominators. Empty groups have undefined rates.",
            table(controls[["bits", "policy", "group", "reads", "ground_pct", "top_pct", "eq_ground_pct", "tie_pct"]]),
            "## Can the physical sampler move between intact states?",
            f"Only layout {get(db, 'diagnostic_layout')} at 16 bits, with {setup['audit_reads']} reads per seed. "
            f"Longer uses {setup['sweep_multiplier']} times the sweeps. Random order samples sites with replacement. "
            f"Parallel tempering uses {setup['replicas']} replicas and {setup['pt_sweeps']} sweeps. "
            "Compute budgets differ. The two fixed-beta tails start from the same baseline reads and "
            f"perform {setup['tail_sweeps']} further sweeps with equal proposal counts. Both allow individual flips. "
            "Mixed substitutes a full chain for each extra single-site proposal. Changed measures decoded "
            "answers that moved. Reoriented is the percentage of multi-qubit chains with intact endpoints "
            "that switched sign. Higher movement alone does not establish better solutions or hardware fidelity.",
            table(check[check.group.isin(["logical", "majority", "unbroken", "single_tail", "mixed_tail"])][
                ["policy", "mode", "group", "reads", "ground_pct", "top_pct", "eq_ground_pct",
                 "final_intact_pct", "changed_pct", "reoriented_pct", "extra_accept_pct"]]),
            "## Do improvements repeat across seeds?",
            "Rates are paired percentage-point changes. Negative excess changes favor the first method. "
            "Wins count seeds with strictly higher optimum rates after averaging layout differences equally. "
            "Differences from Ocean compare allocations under the same policy. Paired effects also record "
            "changes in scale, RMS cut load, exchange error, exact rank, thermal margin and equilibrium. "
            "Same ID means both sides used the same underlying candidate. Tied layouts count cases where "
            "the first selector had multiple winners.",
            table(summary[["contrast", "bits", "delta_ground_pct", "delta_top_pct", "delta_intact_pct",
                           "delta_mean_excess", "wins", "seeds", "sd_pp", "tied_layouts"]]),
            "## Which scores predict physical optimum hits on fresh random allocations?",
            "Only the independent UTC cohort enters this table. Scores use each listed width. Positive Spearman "
            "correlations favor the score. Each layout contributes once when both score and hit rate vary. "
            "Regret averages over tied winners. See cohort_ranks.csv for individual layouts and other outcomes.",
            table(cohort_summary[cohort_summary.outcome == "ground_pct"] if not cohort_summary.empty else cohort_summary),
            "## How do correlations compare on the selected panel?",
            "These descriptive correlations combine the two chain policies on distinct selected IDs. "
            "Reused layouts and seeds are dependent.",
            table(sample_summary[sample_summary.outcome == "ground_pct"] if not sample_summary.empty else sample_summary)])
    report_text = "\n\n".join(lines) + "\n"
    (folder / "report.md").write_text(report_text, encoding="utf-8")
    if echo:
        print(report_text)
    return result, summary, cohort_summary


def archive_scores(case, limit, n_layouts):
    """Rescore a fixed random subset of old 1x UTC candidates without running a sampler."""
    from solvers.simulated_quantum_annealing import EmbeddedProblem, Hardware
    from solvers.simulated_quantum_annealing.s1_hardware import Programmer

    folder = ARCHIVE / case
    path = folder / "benchmark.sqlite"
    if not path.is_file():
        return pd.DataFrame()
    records = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        setup = get(db, "sampling")
        if not setup:
            return pd.DataFrame()
        cfg, beta = get(db, "config"), get(db, "beta")
        selected = {k for k, reasons in get(db, "selection").items() if "random" in reasons}
        eligible = {key for raw, key in db.execute("SELECT recipe,id FROM recipe")
                    if key in selected and json.loads(raw)["multiplier"] == 1.}
        hw = Hardware.ideal_zephyr(m=cfg["zephyr_m"])
        logical = unpack(get(db, "logical"), get(db, "dispatch")["labels"])
        probes = exchange_probes(logical)
        programmers = {b: Programmer(hw, programming(hw, b)) for b in STUDY_WIDTHS if b and b in setup["widths"]}
        layouts = db.execute("SELECT name,embedding FROM topology ORDER BY name").fetchall()
        # Use different minors. Exclude relabelings of the very same chain set.
        layouts = [(name, row) for name, row in layouts if "_m" not in name][:n_layouts]
        for name, mapping in layouts:
            embedding = {int(v): c for v, c in json.loads(mapping).items()}
            ids = [k for k, in db.execute("SELECT id FROM candidate WHERE topology=? ORDER BY id", (name,))
                   if k in eligible]
            for key in np.random.default_rng(873).permutation(ids)[:limit].tolist():
                packed, stats = db.execute("SELECT bqm,stats FROM candidate WHERE id=?", (key,)).fetchone()
                problem = EmbeddedProblem.from_physical(logical, unpack(packed), embedding, hw)
                ranges = json.loads(stats)["range"]
                for bits, programmer in programmers.items():
                    runs = [json.loads(raw)["physical"] for raw, in db.execute(
                        "SELECT stats FROM sample WHERE id=? AND bits=? AND sigma=0 ORDER BY seed", (key, bits))]
                    if len(runs) != len(setup["seeds"]):
                        continue
                    cycle = programmer.program(problem.ideal)
                    saved, = db.execute("SELECT stats FROM program WHERE id=? AND bits=?", (key, bits)).fetchone()
                    if programmed_id(cycle.corrected) != json.loads(saved)["physical_id"]:
                        raise ValueError(f"Archived program changed for {case} {name} {key} at {bits} bits")
                    scores = study_scores(problem, cycle, probes, beta)
                    records.append(dict(case=case, topology=name, id=key, bits=bits,
                                        dynamic_range=ranges["range_physical_normalized"],
                                        physical_peak=ranges["peak_physical"], **flatten(scores),
                                        **{m: np.mean([r[m] for r in runs]) for m in
                                           ("ground_pct", "top_pct", "good10_pct", "mean_excess")}))
    return pd.DataFrame(records)


def analyze_study(profile, output_dir, analysis_folder, echo, archive_cases, archive_limit):
    folders = study_cases(profile, output_dir)
    root = folders[0].parent
    totals, effects, cohorts = [], [], []
    for folder in folders:
        if not (folder / "benchmark.sqlite").is_file():
            print(f"Waiting for stage 1  |  {folder.name}")
            continue
        with database(profile, folder) as db:
            if not get(db, "complete"):
                print(f"Stage 1 incomplete  |  {folder.name}")
                continue
            cfg = get(db, "config")
            if cfg.get("study") != STUDY or cfg["profile"] != profile:
                raise ValueError("Choose a matching Research A output folder")
            print(f"Analyzing {folder.name}...", flush=True)
            result, summary, cohort = study_report(db, folder / analysis_folder, echo)
            totals.append(result)
            if summary is not None:
                effects.append(summary.assign(case=folder.name))
            if cohort is not None and not cohort.empty:
                cohorts.append(cohort.assign(case=folder.name))
    lines = ["# Research Question A", f"Profile {profile}. Counts refer to saved pairs, including sampler checks.",
             table(pd.DataFrame(totals))]
    if profile == "quick":
        lines.append("Smoke test only. The small seed count and short schedules cannot establish performance.")
    if cohorts:
        validation = pd.concat(cohorts, ignore_index=True)
        validation.to_csv(root / "cohort_correlations.csv", index=False)
        hits = validation[validation.outcome == "ground_pct"]
        lines.extend(["## Do scores predict optimum hits on independent UTC draws?",
                      "Entries are median within-layout Spearman correlations by case. Positive values favor "
                      "the score. Missing entries indicate insufficient variation.",
                      table(hits.pivot(index=["bits", "score"], columns="case", values="rho").reset_index())
                      if not hits.empty else "No variable hit rates."])
    if effects:
        all_effects = pd.concat(effects, ignore_index=True)
        all_effects.to_csv(root / "case_effects.csv", index=False)
        lines.append("## Matched physical comparisons at 12 and 16 bits")
        lines.append("Each row subtracts the second method from the first, in percentage points for rates. "
                     "Wins count positive seed-level optimum differences. Tied layouts count multiple winners "
                     "for the first selector. Sampler checks use 16 bits only. The 450 MW case reuses an earlier layout.")
        for heading, labels in [
                ("Changing chain strength", ["ocean local - UTC", "joint local - UTC"]),
                ("Selecting a different allocation", [f"{s} - ocean (utc)" for s in SELECTOR_METRICS]),
                ("Sampler and decoding controls", ["mixed - single tail (utc)", "pt - baseline (utc)",
                         "longer - baseline (utc)", "random_order - baseline (utc)", "fair ties - majority (utc)"])]:
            subset = all_effects[all_effects.bits.isin([12, 16]) & all_effects.contrast.isin(labels)]
            lines.extend([f"### {heading}", table(subset[["case", "bits", "contrast", "delta_ground_pct",
                         "delta_top_pct", "delta_intact_pct", "wins", "seeds", "tied_layouts"]])])
    old, rows = [], []
    for case in archive_cases:
        print(f"Checking archived {case}...", flush=True)
        frame = archive_scores(case, archive_limit, 1 if profile == "quick" else 4)
        if frame.empty:
            continue
        old.append(frame)
        ranks = study_ranks(frame, {"ground_pct": True, "good10_pct": True, "top_pct": True, "mean_excess": False})
        if not ranks.empty:
            rows.append(ranks.assign(case=case))
    if old:
        pd.concat(old, ignore_index=True).to_csv(root / "archive_scores.csv", index=False)
    if rows:
        archived = pd.concat(rows, ignore_index=True)
        archived.to_csv(root / "archive_ranks.csv", index=False)
        hit = archived[archived.outcome == "ground_pct"]
        lines.extend(["## Do the scores also predict earlier physical optimum hits?",
                      "Only randomly selected 1× UTC candidates with complete seeds enter. For each score "
                      "the median within-minor Spearman correlation is shown. A positive sign favors the score. "
                      "Blank cells mean insufficient variation. These are retrospective data.",
                      table(hit.pivot_table(index="score", columns=["case", "bits"], values="spearman",
                                            aggfunc="median").reset_index()) if not hit.empty else "No variable hit rates."])
    elif archive_cases:
        lines.append("No eligible archived comparisons were available.")
    (root / "overview.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print("Overview", root / "overview.md")


# A. Calibrate the two bounds. B. Compare selectors on identical saved pools.

GAMMAS = (1., .975, .95, .90, .80)
DELTAS = (0., .025, .05, .10, .20, np.inf)
AB_WIDTHS = (8, 12, 16)


def ab_data(db, profile):
    """One row per distinct ideal Hamiltonian and width, plus matched raw reads."""
    cfg, setup = get(db, "config"), get(db, "sampling")
    if not get(db, "complete") or cfg["study"] != STUDY or cfg["profile"] != profile or not setup:
        raise ValueError("A/B requires a matching completed Research A study")
    if not set(AB_WIDTHS) <= set(setup["widths"]):
        raise ValueError("A/B needs main trials at 8, 12 and 16 bits")

    programs, _ = study_programs(db)
    programs = programs[programs.bits.isin(AB_WIDTHS)].copy()
    candidates, = db.execute("SELECT count(*) FROM candidate").fetchone()
    if len(programs) != candidates * len(AB_WIDTHS) or programs.duplicated(["id", "bits"]).any():
        raise ValueError("Missing or duplicate candidate programming records")
    panel = pd.DataFrame(get(db, "panel"))
    utc = panel[panel.policy == "utc"]
    programs["ocean"] = programs.id.isin(utc[utc.selector == "ocean"].id)
    programs["validation"] = programs.id.isin(utc[utc.selector == "cohort"].id)
    utc_ids = {key for raw, key in db.execute("SELECT recipe,id FROM recipe")
               if json.loads(raw)["policy"] == "utc"}
    programs["utc"] = programs.id.isin(utc_ids)
    if programs.loc[programs.validation, "id"].isin(panel[panel.selector != "cohort"].id).any():
        raise ValueError("A validation ID also occurs in the selected panel")

    trials, _ = trial_frames(db)
    main = trials[(trials["mode"] == "main") & (trials.group == "majority") & trials.bits.isin(AB_WIDTHS)]
    metrics = [m for m in ("ground_pct", "good10_pct", "feasible_pct", "intact_pct", "top_pct", "mean_excess")
               if m in main]
    seeds = setup["seeds"]
    if (not main.reads.eq(setup["reads"]).all() or main.groupby("seed").sampler_seed.nunique().gt(1).any()
            or main.duplicated(["id", "bits", "seed"]).any()):
        raise ValueError("Read budgets, seed pairing or trial IDs differ")
    measured = {key: group.set_index("seed").reindex(seeds)[metrics].to_numpy(float)
                for key, group in main.groupby(["id", "bits"])}
    expected = {(key, b) for key in panel.id.unique() for b in AB_WIDTHS}
    if measured.keys() != expected or not all(np.isfinite(v).all() for v in measured.values()):
        raise ValueError("Missing matched main trials or outcomes")
    return programs, measured, metrics, seeds


def ab_rules(pool, ocean, quality):
    """Yield lower-is-better scores. Only the empirical B9 benchmark sees outcomes."""
    values = [ObjectiveValues(r.error, r.max_imbalance, r.scale) for r in pool.itertuples()]
    ref = values[ocean]

    def loss(gamma, delta):
        floor, ceiling = gamma * ref.scale, ref.max_imbalance + delta
        return np.array([v.loss(min_scale=floor, max_imbalance=ceiling) for v in values])

    # B1 averages the alternatives exactly, avoiding a random single draw.
    index = np.arange(len(pool))
    yield "B0 Ocean", 0., np.inf, np.where(index == ocean, 0., np.inf)
    yield "B1 random", 0., np.inf, np.where(index != ocean, 0., np.inf)
    yield "B2 range", 0., np.inf, pool.dynamic_range.to_numpy(float)
    yield "B3 scale", 0., np.inf, -pool.scale.to_numpy(float)
    yield "B4 error", 0., np.inf, loss(0., np.inf)
    yield "B5 imbalance", 0., np.inf, pool.max_imbalance.to_numpy(float)
    for gamma in GAMMAS:
        yield "B6 error + scale", gamma, np.inf, loss(gamma, np.inf)
    for delta in DELTAS:
        yield "B7 error + imbalance", 0., delta, loss(0., delta)
    for gamma in GAMMAS:
        for delta in DELTAS:
            yield "B8 constrained", gamma, delta, loss(gamma, delta)
    if quality is not None:
        yield "B9 best observed", 0., np.inf, -quality[:, 0]


def shortlist(loss, k):
    """Expected uniform weights for the best k eligible IDs, sharing cutoff ties."""
    valid = np.isfinite(loss)
    k = min(k, int(valid.sum()))
    if k == 0:
        return np.zeros(len(loss))
    cutoff = np.partition(loss, k - 1)[k - 1]
    tied = valid & score_tie(loss, cutoff)
    better = (loss < cutoff) & ~tied
    return (better + tied * ((k - better.sum()) / tied.sum())) / k


def ab_layout(pool, reads, metrics, seeds, *, case, kind, rows, paired):
    """Score first. An unsampled winner never gets replaced by a sampled runner-up."""
    layout, bits = pool.topology.iloc[0], int(pool.bits.iloc[0])
    ref, = np.flatnonzero(pool.ocean.to_numpy())
    ids = pool.id.to_numpy()
    draws = np.stack([reads.get((key, bits), np.full((len(seeds), len(metrics)), np.nan)) for key in ids])
    observed = np.isfinite(draws[:, 0, 0])
    quality = draws.mean(axis=1)
    complete = kind in ("validation", "sampled")
    if not observed[ref] or (complete and not observed.all()):
        raise ValueError("Missing Ocean control or incomplete physical comparison")
    # Keep Ocean in the available choices, outside correlations on independent draws.
    rank_pool = pool.validation.to_numpy() if kind == "validation" else observed
    error = pool.error.to_numpy(float)
    retained = (pool.exact_best_ground_rank == 1).to_numpy(float)
    direction = np.array([-1. if m == "mean_excess" else 1. for m in metrics])
    for method, gamma, delta, loss in ab_rules(pool, ref, quality if complete else None):
        key = dict(case=case, topology=layout, bits=bits, pool=kind, method=method, gamma=gamma, delta=delta)
        valid = np.isfinite(loss)
        weights = shortlist(loss, 1)
        win = weights > 0
        covered = bool(win.any() and observed[win].all())
        row = dict(**key, candidates=len(pool), sampled=int(observed.sum()), eligible=int(valid.sum()),
                   eligible_pct=100 * valid.mean(), alternative_pct=100 * int(valid.sum() > int(valid[ref])),
                   winners=int(win.sum()), ocean_pct=100 * weights[ref], covered_pct=100 * int(covered),
                   winner_ids=" ".join(ids[win]), missing_ids=" ".join(ids[win & ~observed]))
        rows.append(row)
        if not win.any():
            continue
        selected_error = weights @ error
        row.update(error=selected_error, ocean_error=error[ref], error_reduction=error[ref] - selected_error,
                   error_reduction_pct=100 * (1 - selected_error / error[ref]) if error[ref] > 1e-14 else None,
                   retained_pct=100 * (weights @ retained), scale=weights @ pool.scale.to_numpy(),
                   imbalance=weights[win] @ pool.max_imbalance.to_numpy()[win])
        if not covered:
            continue
        chosen = np.tensordot(weights[win], draws[win], axes=1)
        gains = (chosen - draws[ref]) * direction
        for seed, changes in zip(seeds, gains):
            paired.append(dict(**key, seed=seed, **dict(zip(metrics, changes))))
        for j, name in enumerate(metrics):
            row[name] = chosen[:, j].mean()
            row["gain_" + name] = gains[:, j].mean()
        if not complete:
            continue
        for label, k in (("top5", 5), ("top10pct", int(np.ceil(len(pool) / 10)))):
            w = shortlist(loss, k)
            row[label + "_n"] = min(k, int(valid.sum()))
            for name, value in zip(metrics, w @ quality):
                row[label + "_" + name] = value
        for j, name in enumerate(metrics):
            utility = direction[j] * quality[:, j]
            row["regret_" + name] = utility.max() - weights @ utility
            if not method.startswith(("B0", "B1", "B9")):
                stats = compare_objective(loss[rank_pool], utility[rank_pool])
                for prefix in ("", "eligible_"):
                    rho = stats[prefix + "spearman"]
                    row[prefix + "rho_" + name] = np.nan if rho is None else rho


def ab_timings(db, programs):
    """Time live deterministic scoring on four saved random models, outside the replay."""
    from solvers.simulated_quantum_annealing import EmbeddedProblem, Hardware
    from solvers.simulated_quantum_annealing.s1_hardware import Programmer
    from ..r1_model import PhysicalModel, reconstruct
    from ..r2_objectives import (EmbeddingObjective, hardware_scale, logical_vectors, normalized_error,
                               placement_loads, range_metrics)

    cfg, layout = get(db, "config"), get(db, "diagnostic_layout")
    hw = Hardware.ideal_zephyr(m=cfg["zephyr_m"])
    logical = unpack(get(db, "logical"), get(db, "data")["labels"])
    raw, = db.execute("SELECT embedding FROM topology WHERE name=?", (layout,)).fetchone()
    mapping = {int(v): qs for v, qs in json.loads(raw).items()}
    model = PhysicalModel(logical, hw, mapping)
    block = programs[programs.topology == layout]
    pool = {}
    for key in block[block.validation].id.unique()[:4]:
        packed, = db.execute("SELECT bqm FROM candidate WHERE id=?", (key,)).fetchone()
        pool[key] = EmbeddedProblem.from_physical(logical, unpack(packed), mapping, hw)

    def error_only(problem):
        cycle = programmer.program(problem.ideal)
        actual = reconstruct(problem, cycle, original_units=True)
        return normalized_error(*logical_vectors(problem.logical, actual))

    def imbalance_only(problem):
        return placement_loads(problem, programmer.program(problem.ideal).corrected)["max_imbalance"]

    for bits in AB_WIDTHS:
        config = programming(hw, bits)
        programmer = Programmer(hw, config)
        objective = EmbeddingObjective(model, config)
        saved = block[block.bits == bits].set_index("id")
        for key, problem in pool.items():
            row = saved.loc[key]
            np.testing.assert_allclose(objective.measure(problem), [row.error, row.max_imbalance, row.scale],
                                       rtol=1e-10, atol=1e-14)
        paths = {"B2 range_metrics": lambda p: range_metrics(p, hw)["range_physical_normalized"],
                 "B3 scale": lambda p: hardware_scale(p, hw), "B4/B6 error": error_only,
                 "B5 imbalance": imbalance_only, "B7/B8 objective": objective}
        for name, score in paths.items():
            yield dict(case=cfg["case"], topology=layout, bits=bits, path=name, candidates=len(pool),
                       **benchmark(score, pool.values(), repeats=3))


def ab_summary(results, paired, folder):
    """Average layouts within cases, then give each case and width equal weight."""
    keys = ["pool", "method", "gamma", "delta"]
    groups = ["case", "bits", *keys]
    outcomes = [k for k in paired if k not in (*groups, "topology", "seed")]
    physical = outcomes + ["gain_" + k for k in outcomes]
    numeric = [k for k in results.select_dtypes(include="number") if k not in groups]
    by_layout = results.groupby(groups)
    summary = by_layout[numeric].mean()
    summary["layouts"] = by_layout.size()
    summary["rho_layouts"] = by_layout.rho_ground_pct.count()
    summary["covered_layouts"] = by_layout.ground_pct.count()
    seeds = paired.groupby([*groups, "seed"]).ground_pct.mean().reset_index()
    seeds["win"] = seeds.ground_pct > 1e-12
    repeats = seeds.groupby(groups)
    summary["winning_seeds"] = repeats.win.sum()
    summary["seeds"] = repeats.size()
    summary["seed_sd_pp"] = repeats.ground_pct.std()
    # Missing winners depend on the selector. Never compare averages over different layouts.
    incomplete = summary.covered_layouts < summary.layouts
    summary.loc[incomplete, physical + ["winning_seeds", "seeds", "seed_sd_pp"]] = np.nan
    summary = summary.reset_index()
    summary.to_csv(folder / "by_case_width.csv", index=False)

    # Keep the archived control and raw energy comparisons in the per-case breakdown.
    primary = summary[summary.case != "anchor12"]
    if primary.empty:
        primary = summary
    columns = [k for k in numeric if "mean_excess" not in k and k != "scale"]
    grouped = primary.groupby(keys)
    overall = grouped[columns].mean()
    overall["rho_groups"] = grouped.rho_layouts.sum()
    overall["groups"] = grouped.layouts.sum()
    overall.loc[overall.covered_pct < 100, [k for k in physical if k in columns]] = np.nan
    if "gain_good10_pct" not in overall:
        overall["gain_good10_pct"] = np.nan
    overall = overall.reset_index()
    overall.to_csv(folder / "ablation.csv", index=False)
    grid = overall[overall.method == "B8 constrained"].set_index(["gamma", "delta"])
    full = grid[grid.pool == "utc"][["eligible_pct", "alternative_pct", "ocean_pct",
                                     "error_reduction_pct", "retained_pct", "covered_pct"]]
    measured = grid[grid.pool == "validation"][["eligible_pct", "ocean_pct", "gain_ground_pct",
                    "gain_good10_pct", "gain_intact_pct", "regret_ground_pct"]]
    calibration = full.add_prefix("utc_").join(measured.add_prefix("validation_")).reset_index()
    calibration.to_csv(folder / "calibration.csv", index=False)
    return calibration, overall, summary


def ab_report(folder, profile, results, calibration, overall, summary, timings, echo):
    counts = results[results.method == "B0 Ocean"].groupby(["case", "pool", "bits"]).agg(
        layouts=("topology", "size"), candidates=("candidates", "sum"), sampled=("sampled", "sum")).reset_index()
    counts.to_csv(folder / "coverage.csv", index=False)
    search = overall[overall.pool.isin(["utc", "full"])]
    coverage = search.groupby(["pool", "method"]).covered_pct.agg(
        settings="size", fully_measured=lambda x: (x == 100).sum(), min_pct="min", max_pct="max")
    lines = ["# Objective calibration and ablation", f"Research A, {profile} profile. Retrospective analysis "
             "at 8, 12 and 16 bits. Selection and evaluation use the same width within each layout. "
             "All physical outcomes use raw majority decoding before descent.",
             "## Which questions can the saved runs answer?",
             "The utc pool contains the original UTC search candidates. The full pool adds local strengths. "
             "Both exclude validation draws. All candidates have programming and exact measurements. "
             "A physical result for a full-pool choice requires reads for every tied winner. Missing IDs are "
             "in missing_winners.csv. A missing winner leaves the aggregate physical rates and gains blank. "
             "Results for individual covered layouts remain in by_layout.csv.",
             "The validation pool compares Ocean with the independent random UTC draws. The sampled pool "
             "contains all measured IDs, including targeted winners and local strengths. It is descriptive. "
             "Each pool counts distinct candidate IDs once. Counts below are for 12 bits. "
             "coverage.csv gives counts for all widths.",
             table(counts[counts.bits == 12].drop(columns="bits")),
             "Fully measured counts settings where every winner has reads on every layout and width. "
             "The last two columns give the lowest and highest coverage across settings. "
             "B1 needs every alternative because its prediction is the uniform average.",
             table(coverage.reset_index()),
             "## A. How much search freedom do the bounds leave?",
             "The scale floor is gamma times Ocean scale. The imbalance limit is Ocean imbalance plus delta. "
             "An infinite delta removes the ceiling. Ocean always uses UTC on the same layout. "
             "Eligibility is the percentage of candidates passing both limits. Alternative is the percentage "
             "of layouts with another eligible ID. Ocean is its selection probability under uniform ties. "
             "Covered is the percentage of layouts with reads for every winner. Retained allows exact ground ties.",
             "The left columns describe the UTC search pool. Physical gains on the right come from reranking "
             "the smaller validation pool. Positive gains favor the selector. No configuration was chosen using "
             "these outcomes. calibration.csv also includes Good10 and regret.",
             table(calibration.drop(columns=["validation_gain_good10_pct", "validation_regret_ground_pct"])),
             "## B. Which components help?",
             "B0 fixes Ocean. B1 averages a uniform draw from the alternatives. B2–B5 optimize a single score. "
             "B6 and B7 minimize error with one bound. B8 uses both. The tables show strict B8 and all "
             "single-bound variants. ablation.csv includes the entire B8 grid. B9 uses observed optimum hits "
             "on these same seeds and is an optimistic benchmark.",
             "Within each layout we average matched seeds for every candidate. Rates and gains are percentages "
             "and percentage points. Regret is the gap to the best observed candidate in the same pool. "
             "Top-5 and top-10% report mean shortlist quality, capped at the eligible count, sharing cutoff ties. "
             "Validation correlations exclude Ocean. Rejections tie for worst rank. Eligible correlations drop "
             "rejections. Undefined correlations are omitted. Results average layouts within case and width, "
             "then case-width means equally. Good10 uses only cases with a feasibility criterion. "
             "Shared seeds and layouts make these comparisons dependent."]
    if "anchor12" in set(summary.case) and summary.case.nunique() > 1:
        lines.insert(2, "The archived anchor12 control appears in the breakdowns only. "
                     "The pooled comparisons use the other cases.")
    if profile == "quick":
        lines.insert(1, "**Smoke test only.**")
    for name in ("validation", "sampled"):
        rows = overall[(overall.pool == name) & ((overall.method != "B8 constrained") |
                       ((overall.gamma == 1.) & (overall.delta == 0.)))]
        lines.extend([f"### {name.capitalize()} pool",
                      table(rows[["method", "gamma", "delta", "ground_pct", "gain_ground_pct", "regret_ground_pct",
                                  "top5_ground_pct", "top10pct_ground_pct", "gain_good10_pct", "gain_intact_pct"]]),
                      table(rows[["method", "gamma", "delta", "eligible_pct", "ocean_pct", "rho_ground_pct",
                                  "eligible_rho_ground_pct", "rho_groups", "groups"]])])
    strict = summary[(summary.pool == "validation") & (summary.method == "B8 constrained") &
                     (summary.gamma == 1.) & (summary.delta == 0.)]
    lines.extend(["### Strict B8 against Ocean in the validation pool by case and width",
                  "A winning seed has a positive average gain in optimum hits across layouts. "
                  "The standard deviation is across these matched seed gains in percentage points.",
                  table(strict[["case", "bits", "layouts", "alternative_pct", "ocean_pct", "gain_ground_pct",
                                "gain_intact_pct", "winning_seeds", "seeds", "seed_sd_pp"]]),
                  "## What does scoring cost?",
                  "Timing requires a live scoring pass. The stored trials alone do not give the cost of B8."])
    if not timings.empty:
        lines.extend(["Median microseconds per candidate across cases. Each case times three passes on "
                      "four saved validation candidates after warm-up. B2 includes the full range diagnostics. "
                      "B4/B6 share the error calculation. B7/B8 share the complete objective. "
                      "Model construction and sampling are excluded.",
                      table(timings.pivot_table(index="path", columns="bits", values="microseconds_per_candidate",
                                                aggfunc="median").reset_index())])
    lines.append("See by_case_width.csv for seed wins and dispersion, by_layout.csv for winner IDs and "
                 "per-metric diagnostics, and paired_seeds.csv for gains over Ocean by seed. "
                 "Mean excess is reported in case-specific energy units. Its gain is positive for lower energy.")
    report = "\n\n".join(lines) + "\n"
    (folder / "report.md").write_text(report, encoding="utf-8")
    if echo:
        print(report)


def analyze_objectives(profile, output_dir, echo, time_scores):
    folders = study_cases(profile, output_dir)
    folder = folders[0].parent / "objective_ab"
    rows, paired, costs = [], [], []
    for case in folders:
        print(f"Replaying A/B  |  {case.name}", flush=True)
        uri = (case / "benchmark.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            programs, reads, metrics, seeds = ab_data(db, profile)
            if time_scores:
                costs.extend(ab_timings(db, programs))
        for (_, bits), block in programs.groupby(["topology", "bits"]):
            pools = {"utc": block.utc & ~block.validation, "full": ~block.validation,
                     "validation": block.validation | block.ocean,
                     "sampled": block.id.map(lambda key: (key, bits) in reads)}
            for kind, mask in pools.items():
                ab_layout(block[mask], reads, metrics, seeds, case=case.name, kind=kind, rows=rows, paired=paired)

    folder.mkdir(parents=True, exist_ok=True)
    results, pairs, timings = map(pd.DataFrame, (rows, paired, costs))
    results.to_csv(folder / "by_layout.csv", index=False)
    pairs.to_csv(folder / "paired_seeds.csv", index=False)
    timings.to_csv(folder / "score_costs.csv", index=False)
    missing = results[results.missing_ids != ""]
    missing[["case", "topology", "bits", "pool", "method", "gamma", "delta", "missing_ids"]].to_csv(
        folder / "missing_winners.csv", index=False)
    calibration, overall, summary = ab_summary(results, pairs, folder)
    ab_report(folder, profile, results, calibration, overall, summary, timings, echo)
    print("A/B report", folder / "report.md")


# C. Paired comparisons on fresh instances, with separate held-out rankings.

def cd_validation(programs, means, reference):
    """Integrate over all ties on the independent pool. Rank the random draws alone."""
    for bits, rows in programs.items():
        controls = {r["topology"]: r for r in rows if r["role"] == "ocean"}
        for name in [*controls, None]:
            ocean = controls[name or reference]
            pool = [ocean] + [r for r in rows if r["role"] == "cohort" and (not name or r["topology"] == name)]
            quality = means.loc[[(r["id"], bits) for r in pool], "ground_pct"].to_numpy(float)
            for method, scores in cd_rules(pool, ocean):
                chosen = shortlist(scores, 1) @ quality
                stats = compare_objective(scores[1:], quality[1:])
                yield dict(scope="within" if name else "across", topology=name or "all", bits=bits,
                           selector=method, candidates=len(pool), eligible=np.isfinite(scores).sum(),
                           ground_pct=chosen, gain_pp=chosen - quality[0], regret_pp=quality.max() - chosen,
                           top5_pct=shortlist(scores, 5) @ quality,
                           top10pct_ground=shortlist(scores, int(np.ceil(len(pool) / 10))) @ quality,
                           rho=stats["spearman"], eligible_rho=stats["eligible_spearman"])


def cd_results(db, cfg, setup):
    programs = {b: cd_programs(db, b) for b in CD_WIDTHS}
    reference = get(db, "diagnostic_layout")
    panel = get(db, "panel")
    replay = [r for bits, rows in programs.items()
              for r in cd_panel(rows.copy(), reference, [cfg["seed"], bits, 91])]
    if panel != replay:
        raise ValueError("Frozen choices differ from the saved scores or selector settings")
    trials, _ = trial_frames(db)
    trials = trials[(trials["mode"] == "main") & (trials.group == "majority")]
    expected = {(r["id"], r["bits"], s) for r in panel for s in setup["seeds"]}
    actual = set(trials[["id", "bits", "seed"]].itertuples(index=False, name=None))
    if (actual != expected or len(trials) != len(expected) or not trials.reads.eq(setup["reads"]).all()
            or trials.groupby("seed").sampler_seed.nunique().ne(1).any()):
        raise ValueError("Missing or unpaired C measurements")
    metrics = [k for k in ("ground_pct", "good10_pct", "feasible_pct", "intact_pct", "top_pct", "mean_excess")
               if k in trials]
    if not np.isfinite(trials[metrics].to_numpy(float)).all():
        raise ValueError("Incomplete C outcomes")
    means = trials.groupby(["id", "bits"])[metrics].mean()
    validation = pd.DataFrame(cd_validation(programs, means, reference))
    choices = pd.DataFrame([r for r in panel if r["scope"] != "validation"])
    scores = pd.DataFrame([r for rows in programs.values() for r in rows])
    observed = scores.merge(means[["ground_pct"]].reset_index(), on=["id", "bits"], validate="one_to_one")
    observed["best_local"] = observed.groupby(["bits", "topology"]).ground_pct.transform("max")
    observed["best_global"] = observed.groupby("bits").ground_pct.transform("max")
    choices = choices.merge(observed, on=["id", "bits", "topology"], validate="many_to_one")
    choices["unit"] = np.where(choices.scope == "within", choices.topology, "all")
    best = np.where(choices.scope == "within", choices.best_local, choices.best_global)
    choices["regret_pp"] = best - choices.pop("ground_pct")
    layouts = {name: json.loads(stats) for name, stats in db.execute("SELECT name,stats FROM topology")}
    choices["max_length"] = choices.topology.map(lambda name: layouts[name]["max_length"])
    choices["eligible_pct"] = 100 * choices.eligible / choices.candidates
    choices["ocean_pct"] = 100 * (choices.id == choices.reference)
    pairs = choices.merge(trials[["id", "bits", "seed", *metrics]], on=["id", "bits"])
    keys = ["scope", "unit", "bits", "seed"]
    pairs = pairs.set_index(keys)
    for control, prefix in (("Ocean", "gain_"), ("Random eligible", "vs_eligible_")):
        base = pairs[pairs.selector == control].reindex(pairs.index)
        for m in metrics:
            direction = -1 if m == "mean_excess" else 1
            pairs[prefix + m] = direction * (pairs[m] - base[m].to_numpy())
        if control == "Ocean":
            pairs["error_reduction_pct"] = 100 * (1 - pairs.error / base.error.where(base.error > 1e-14).to_numpy())
    return pairs.reset_index(), validation


def cd_report(folder, pairs, validation, profile, setup, echo):
    keys = ["case", "scope", "bits", "selector"]
    physical = ["ground_pct", "gain_ground_pct", "vs_eligible_ground_pct", "gain_good10_pct",
                "gain_feasible_pct", "gain_intact_pct", "regret_pp"]
    cols = [*physical, "gain_top_pct", "error_reduction_pct", "eligible_pct", "ocean_pct", "ties"]
    pairs.to_csv(folder / "c_paired_seeds.csv", index=False)
    validation.to_csv(folder / "c_validation.csv", index=False)
    # Average layouts before counting winning seeds. Each problem has equal weight.
    seeds = pairs.groupby([*keys, "seed"])[cols].mean().reset_index()
    groups = seeds.groupby(keys)
    widths = groups[cols].mean()
    widths["seed_sd_pp"] = groups.gain_ground_pct.std()
    widths["winning_seeds"] = groups.gain_ground_pct.agg(lambda a: (a > 1e-12).sum())
    widths = widths.reset_index()
    widths.to_csv(folder / "c_case_width.csv", index=False)
    cases = widths.groupby(["case", "scope", "selector"])[cols].mean().reset_index()
    cases.to_csv(folder / "c_instances.csv", index=False)
    grouped = cases.groupby(["scope", "selector"])
    overall = grouped[cols].mean()
    overall["instance_sd_pp"] = grouped.gain_ground_pct.std()
    overall["wins"] = grouped.gain_ground_pct.agg(lambda a: (a > 1e-12).sum())
    overall["wins_vs_eligible"] = grouped.vs_eligible_ground_pct.agg(lambda a: (a > 1e-12).sum())
    overall = overall.reset_index()
    overall.to_csv(folder / "c_summary.csv", index=False)
    held = validation.groupby(["scope", "selector"])[
        ["ground_pct", "gain_pp", "regret_pp", "top5_pct", "top10pct_ground", "rho", "eligible_rho"]].mean()
    held["rho_groups"] = validation.groupby(["scope", "selector"]).rho.count()
    held = held.reset_index()
    lines = ["# C. Generalization to fresh problems",
             f"{profile} profile, {cases.case.nunique()} instances, 8/12/16 bits, {len(setup['seeds'])} matched seeds, "
             f"{setup['reads']} reads and {setup['sweeps']} sweeps. Raw majority decoding, no ICE or descent.",
             f"B8 minimizes normalized error with Ocean's scale floor and an imbalance allowance of {CD_DELTA}. "
             "B7 omits the scale floor. Relaxed B8 allows 0.20. Random eligible samples uniformly from B8's "
             "eligible set, including Ocean. Random excludes the Ocean allocations. One seeded order breaks ties.",
             "Gains over Ocean and differences from random eligible are in percentage points. Wins count "
             "instances after averaging seeds, layouts and widths. Good10 and feasibility cover dispatch and "
             "independent set only. Intact measures reads with no broken chain. Positive gains favor the selector.",
             "Search regret is the gap to the highest seed-averaged hit rate observed among sampled candidates "
             "in the same scope and width, including held-out draws. It is an optimistic empirical comparison. "
             "The full search pool has scores for every candidate and physical reads for selected IDs only.",
             "Within each layout the reference is its own Ocean allocation. Across layouts all candidates "
             "use Ocean on the first compact layout. The selected layout is recorded in c_paired_seeds.csv. "
             "An extended suffix denotes a deliberate longer-chain stress case."]
    if profile == "quick":
        lines.insert(1, "**Smoke test only.**")
    for scope in ("within", "across"):
        lines.extend([f"## {scope.capitalize()} layouts",
                      table(overall[overall.scope == scope][["selector", *physical, "wins", "wins_vs_eligible",
                                                            "instance_sd_pp"]]),
                      "### B8 by instance",
                      table(cases[(cases.scope == scope) & (cases.selector == "B8")][
                          ["case", *physical, "error_reduction_pct", "eligible_pct", "ocean_pct", "ties"]]),
                      "### Independent draws plus reference Ocean",
                      "These comparisons average ties. Regret uses the best observed hit rate in this smaller pool. "
                      "Shortlists average up to the requested number of eligible candidates. Spearman correlations "
                      "exclude Ocean. Undefined groups are omitted.",
                      table(held[held.scope == scope].drop(columns="scope"))])
    report = "\n\n".join(lines) + "\n"
    (folder / "c_report.md").write_text(report, encoding="utf-8")
    if echo:
        print(report)
    print("C report", folder / "c_report.md")


# D. Deterministic timings need only the stage 1 models.

def cd_timings(db, cfg):
    from solvers.simulated_quantum_annealing import Hardware
    from ..r1_model import PhysicalModel
    from ..r2_objectives import EmbeddingObjective, logical_vectors, normalized_error, placement_loads

    hw = Hardware.ideal_zephyr(m=cfg["zephyr_m"])
    logical = unpack(get(db, "logical"), get(db, "data")["labels"])
    layouts = {name: {int(v): qs for v, qs in json.loads(raw).items()}
               for name, raw in db.execute("SELECT name,embedding FROM topology ORDER BY name")}
    baseline = get(db, "diagnostic_layout")
    quick = cfg["profile"] == "quick"
    # Controlled growth from the same compact minor, separate from the sampled layouts.
    for length in ((4,) if quick else (4, 6, 8, 10)):
        if max(map(len, layouts[baseline].values())) < length:
            layouts[f"stress_{length}"] = extend_chain(layouts[baseline], hw, length)
    seeds = range(cfg["seed"] + 9000, cfg["seed"] + 9000 + (2 if quick else 8))

    def build(seed):
        return model.allocate(fields="random", couplers="random", seed=seed)

    def error(item):
        p, cycle = item
        a, b = logical_vectors(p.logical, p.effective_logical(cycle.corrected))
        return normalized_error(a, b * (1. / cycle.factor))

    def imbalance(item):
        return placement_loads(item[0], item[1].corrected)["max_imbalance"]

    for name, mapping in layouts.items():
        model = PhysicalModel(logical, hw, mapping)
        lengths = list(map(len, mapping.values()))
        pool = [build(s) for s in seeds]
        for bits in CD_WIDTHS:
            ref = EmbeddingObjective(model, programming(hw, bits))
            score = EmbeddingObjective(model, programming(hw, bits), min_scale=ref.min_scale,
                                       max_imbalance=ref.max_imbalance + CD_DELTA)
            programmer = score.programmer
            cycles = [(p, programmer.program(p.ideal)) for p in pool]
            cached = [score.measure(p) for p in pool]
            for item, values in zip(cycles, cached):
                np.testing.assert_allclose([error(item), imbalance(item), item[1].factor], values)
                if score(item[0]) != score.loss(values):
                    raise ValueError("Live and cached objective disagree")
            paths = {
                "construction": (build, seeds),
                "scaling": (lambda p: programmer.scaling_factor(p.ideal), pool),
                "dac_only": (lambda item: programmer.quantise(item[1].scaled), cycles),
                "programming": (lambda p: programmer.program(p.ideal), pool),
                "error": (error, cycles), "imbalance": (imbalance, cycles),
                "objective": (score, pool), "cached_loss": (score.loss, cached),
                "build_and_score": (lambda s: score(build(s)), seeds),
            }
            for path, (fn, samples) in paths.items():
                yield dict(case=cfg["case"], topology=name, bits=bits, spins=len(lengths), qubits=sum(lengths),
                           max_length=max(lengths), cuts=sum(2**(n - 1) - 1 for n in lengths),
                           path=path, candidates=len(pool), **benchmark(fn, samples, repeats=2 if quick else 3))


def cd_timing_report(folder, rows):
    costs = pd.DataFrame(rows)
    costs.to_csv(folder / "d_timings.csv", index=False)
    live = costs[~costs.topology.str.startswith("stress_")]
    medians = live.pivot_table(index="path", columns="bits", values="microseconds_per_candidate", aggfunc="median")
    growth = costs.pivot_table(index=["spins", "max_length"], columns="path", values="microseconds_per_candidate",
                               aggfunc="median")
    lines = ["# D. Scoring cost", "Median microseconds per candidate after warm-up. Each stage runs separately. "
             "Programming includes scaling, DAC quantization and group correction. Error and imbalance reuse "
             "a corrected program. Cached loss applies bounds to stored measurements. Construction uses a "
             "prepared layout. No timing includes annealing, model setup or database I/O.",
             "## Layouts used in C", table(medians.reset_index()),
             "## Size and chain length including controlled extensions",
             "The stress rows in d_timings.csv extend one chain on the same compact layout. The table pools "
             "widths and layouts. Use case, topology, cut count and width in the CSV for matched comparisons.",
             table(growth[["construction", "programming", "imbalance", "objective", "build_and_score"]].reset_index()),
             "Projected seconds for 100,000 evaluations in the CSV assume serial execution at the measured rate."]
    (folder / "d_report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print("D report", folder / "d_report.md")


def analyze_cd(profile, output_dir, echo, time_scores):
    cases = study_cases(profile, output_dir or CD_ROOT)
    folder = cases[0].parent
    pairs, validation, costs, waiting = [], [], [], []
    settings = None
    for case in cases:
        print("C/D  | ", case.name, flush=True)
        uri = (case / "benchmark.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            cfg = get(db, "config")
            if (not get(db, "complete") or cfg["study"] != CD_STUDY or cfg["profile"] != profile
                    or cfg["case"] != case.name or cfg["delta"] != CD_DELTA or cfg["gamma"] != 1.):
                raise ValueError(f"Finish the matching C/D stage 1 for {case.name}")
            if time_scores:
                costs.extend(cd_timings(db, cfg))
            setup = get(db, "sampling")
            if not setup or db.execute("SELECT count(*) FROM trial").fetchone()[0] != get(db, "expected_trials"):
                waiting.append(case.name)
                continue
            if setup.get("study") != CD_STUDY or settings not in (None, setup):
                raise ValueError("Inconsistent C sampling settings across cases")
            settings = setup
            p, v = cd_results(db, cfg, setup)
            pairs.append(p.assign(case=case.name))
            validation.append(v.assign(case=case.name))
    if costs:
        cd_timing_report(folder, costs)
    if waiting:
        print("C needs stage 2 for", ", ".join(waiting))
    else:
        cd_report(folder, pd.concat(pairs, ignore_index=True), pd.concat(validation, ignore_index=True),
                  profile, settings, echo)


def original_experiment(profile, output_dir, analysis_folder, echo):
    include_original = False  # Also analyze the original quick/main database, if present

    folders = []
    if include_original and output_dir is None:
        original = ROOT / profile_name(profile)
        if (original / "benchmark.sqlite").is_file():
            folders.append(original)
    try:
        folders.extend(experiments(profile, output_dir))
    except FileNotFoundError:
        if not folders:
            raise

    frames, switches = [], {}
    for folder in folders:
        if not (folder / "benchmark.sqlite").exists():
            print("No saved data yet", folder)
            continue
        with database(profile, folder) as db:
            if not get(db, "complete"):
                print("Stage 1 is incomplete", folder)
                continue
            cfg = get(db, "config")
            if cfg["profile"] != profile_name(profile):
                raise ValueError("Profile differs from stage 1")
            print(f"Analyzing {folder.name}...", flush=True)
            summary = report(db, folder / analysis_folder, echo, switches)
            if (folder.parent / "cases.json").exists():
                frames.append(summary.assign(case=folder.name, penalty=cfg["penalty"]))
    if frames:
        compare_cases(frames, folders[-1].parent, switches)
        print("Overview", folders[-1].parent / "overview.md")


if __name__ == "__main__":
    profile = "long"              # Match candidate generation and sampling
    output_dir = None
    original_suite = False
    validation_cd = True          # False restores A/B or the earlier Research A reports
    objective_ab = True           # False restores the previous Research A reports
    time_scores = True            # Time deterministic scoring on saved models. No sampling.
    analysis_folder = "analysis"
    echo = False
    archive_cases = ["d300_exact1.1", "d375_exact1.1", "d450_exact1.1"]  # [] skips retrospective scoring
    archive_limit = 6 if profile == "quick" else 24  # Per minor, at 1x UTC

    if original_suite:
        original_experiment(profile, output_dir, analysis_folder, echo)
    elif validation_cd:
        analyze_cd(profile, output_dir, echo, time_scores)
    elif objective_ab:
        analyze_objectives(profile, output_dir, echo, time_scores)
    else:
        analyze_study(profile, output_dir, analysis_folder, echo, archive_cases, archive_limit)
