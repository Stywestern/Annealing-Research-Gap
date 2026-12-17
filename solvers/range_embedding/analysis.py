"""Numerical analysis of the saved stage 1 and stage 2 data. No sampling.

Choose the saved experiment in the execution block at the bottom.
"""

import json
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "solvers.range_embedding"

import numpy as np
import pandas as pd

from .demonstration_v1 import ROOT, database, experiments, get, profile_name
from .r5_evaluation import compare_objective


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
        f"Each block uses {len(setup['seeds'])} seed(s) and {setup['reads']} reads per seed. "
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
            "### What did the feasible reads cost?",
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
        costs["total_reads"] = reads.groupby(ids).reads.sum()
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
    """Pool feasible reads across seeds. An empty feasible set has undefined cost."""
    cols = ["cost_regret_pct", "feasible_g1_mw"]
    weighted = frame[cols].astype(float).mul(frame.feasible_reads, axis=0)
    totals = frame[keys + ["feasible_reads"]].join(weighted).groupby(keys).sum()
    totals[cols] = totals[cols].div(totals.feasible_reads.replace(0, np.nan), axis=0)
    return totals


def temperature_section(db, reads, programs, setup, lines, export):
    """Use the same recipes and seeds at every temperature, including the nominal runs."""
    nominal = get(db, "temperature_mk")
    temperatures = [nominal, *setup["temperatures"]]
    cols = ["id", "bits", "stage", "seed", "intact_reads_pct", "ground_pct", "target_pct", "rival_pct",
            "feasible_pct", "feasible_reads", "cost_regret_pct", "feasible_g1_mw"]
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
    keys += ["temperature_mk", "beta"]
    metrics = ["intact_reads_pct", "ground_pct", "target_pct", "rival_pct", "feasible_pct"]
    means = frame.groupby(keys)[metrics].mean().join(pooled_costs(frame, keys)).reset_index()
    means = means.merge(programs, on=["id", "bits"], validate="many_to_one")
    means["beta_gap"] = means.exact_beta_gap * means.beta / get(db, "beta")
    means["beta_margin"] = means.exact_beta_margin * means.beta / get(db, "beta")
    means["preference_pp"] = means.target_pct - means.rival_pct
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


def switch_section(switches, lines, folder):
    """Match by recipe and actual chain mapping across the two dispatch objectives."""
    if not switches:
        return
    lines.append("## Does the programmed model respond when G1 changes price?")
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
    pairs.to_csv(folder / "price_switch.csv", index=False)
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
    runs.to_csv(folder / "price_switch_sampling.csv", index=False)
    lines.extend([
        "Positive G1 shift means higher feasible G1 output when it costs less. Only pairs with feasible "
        "reads at both prices contribute to the shift. Response is the average target-minus-rival hit "
        "rate across the two prices, in percentage points. Each recipe gets equal weight.",
        table(runs.groupby(["bits", "stage", "temperature_mk"]).agg(pairs=("topology", "size"),
              valid=("g1_shift_mw", "count"), g1_shift_mw=("g1_shift_mw", "mean"),
              response_pp=("response_pp", "mean")).reset_index()),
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
            switches[switch] = dict(programs=programs, target=target, rival=rival, penalty=cfg["penalty"],
                price=cfg["generators"][0][1], setup=setup, samples=pd.DataFrame(),
                mapping=dict(db.execute("SELECT name,embedding FROM topology")))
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
    export("sampling", reads)
    if controls_by_width:
        temperatures = temperature_section(db, reads, programs, setup, lines, export)
        if switch and switches is not None:
            switches[switch]["samples"] = temperatures
    # Compare only completed seed blocks. Never treat seeds or aliases as new candidates.
    conditions = ["bits", "sigma", "stage"]
    metrics = ["ground_pct", "top_pct", "top5_pct", "mean_excess", "feasible_pct", "good1_pct",
               "good10_pct", "intact_reads_pct"]
    block = reads.groupby(["id", "random_pool", *conditions])
    means = block[metrics].mean()
    if "cost_regret_pct" in reads:
        means = means.join(pooled_costs(reads, ["id", "random_pool", *conditions]))
        metrics.append("cost_regret_pct")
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
    export("overview", pd.DataFrame(summary))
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
             "the original optimum anyway. Width 0 is continuous. Each new case uses its own calibrated penalty, "
             "so the price comparison also includes any change in the calibrated penalty.",
             table(combined.groupby(["case", "penalty", "bits"]).agg(
                 layouts=("topology", "size"), keep_pct=("retained_pct", "mean"),
                 no_erasure=("no_erasure", "sum"), lost_despite_survival=("lost_without_erasure", "sum"),
                 mean_median_rank=("median_rank", "mean"), reversals_pct=("reversals_pct", "mean"),
                 ocean_reversals_pct=("ocean_reversals_pct", "mean")).reset_index()),
             "## Does moving the largest interaction help?",
             "These comparisons use the Ocean allocation and the same physical chains. "
             "Changing a spin assignment can also change other interactions. Scale gain is relative "
             "to the parent assignment. Negative reversal changes favor reassignment."]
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
    switch_section(switches, lines, folder)
    (folder / "overview.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    profile = "quick"
    output_dir = None
    analysis_folder = "analysis"
    echo = False             # True also prints the full Markdown report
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
