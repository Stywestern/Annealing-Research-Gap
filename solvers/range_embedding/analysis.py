"""Analysis of dataset_generator.py exports. Edit the execution block at the end.

Rounds end at 3 (discovery), 8 (mechanisms) and 10 (ranking). Only a separate,
explicit final run can evaluate new grids. No sampler or database writes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest, false_discovery_control, rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STAGES = ("dataset_specs", "reliability", "variance", "feature_effects", "concept_validation",
          "concept_contributions", "interactions", "problem_conditions", "controlled_experiments",
          "objective_models", "selection_performance")
# Fixed hypotheses. '-' means lower values are predicted to be better. No outcomes,
# identifiers, experimental flags or fitted scores are admitted as predictors.
GROUPS = {
    "geometry": """-n_physical -longest -n_chained -length_sd -length_p90 -mean_diameter
        -max_diameter -extra_bonds -weighted_length -length_mw -branch_sites -even_load_share
        -chained_load_share -leaf_share -branching_fraction -even_chains -n_dispatch_ge4""",
    "contacts": """-single_link_share -heavy_single_share -dispatch_single -slack_single
        -single_squared -single_unweighted -inverse_contacts -inverse_contacts_squared
        -concentrated_end -inverse_sites -site_imbalance -peak_per_bond -peak_rms_per_bond
        +active_contacts""",
    "integrity": """-cut_mw -cut_conflict_mw -cut_contrast -cut_conflict -cut_load -dispatch_cut
        -cut_tail -cut_conflict_tail -cut_excess_mw -contact_contrast -dispatch_contrast_mw
        -dispatch_contrast -slack_contrast -contrast_p90 -contrast_max -contrast_rms -contrast_load
        -contrast_relative -contrast_l1 -contrast_site_mean -stress_mw -stress_p90 -stress_ends
        +aligned_probability +weak_chain_probability +stability_margin -mean_stress
        -chain_conflict -local_risk +min_bond""",
    "preservation": """+landscape_correlation +flip_fidelity +coefficient_fidelity -relative_error -erased_l1
        -max_logical_error +preference_agreement -dispatch_error -field_contrast_error
        -mw_projection_error -slack_projection_error -exchange_tail_error -exchange_mean_error
        +exchange_alignment -exchange_mw_error +exchange_fidelity""",
    "distinguishability": """+log_gap +lower_gap +scale -ideal_range -programmed_range +rms_exchange_gap
        +few_preferences +thermal_preference +exchange_low_gap +exchange_mw_gap""",
    "accessibility": """+negative_barrier +negative_high_barrier +unblocked_fraction
        +log_initiation +log_completion -weak_support""",
}
# These duplicate or nearly duplicate other terms. Screen separately, exclude from joint fits.
ALIASES = {"mean_length": "geometry", "contact_load_rms": "contacts", "site_contrast": "integrity"}
CAT = {k[1:]: (group, -1 if k[0] == "-" else 1)
       for group, terms in GROUPS.items() for k in terms.split()}
CAT.update({k: (v, -1) for k, v in ALIASES.items()})
TERMS = list(CAT)
SIGNALS = np.array([CAT[t][1] for t in TERMS])
FAMILIES = list(GROUPS)
FAMILY = np.array([FAMILIES.index(CAT[t][0]) for t in TERMS])
FIT = np.array([k not in ALIASES for k in TERMS])
ROUTING = np.array([k in GROUPS["geometry"].replace("-", "").split() or CAT[k][0] == "contacts"
                    or k in GROUPS["integrity"].split("+aligned_probability")[0].replace("-", "").split()
                    for k in TERMS]) & FIT
REFERENCES = {"integrity": "mean_intact", "preservation": "exchange_fidelity",
              "distinguishability": "thermal_preference", "accessibility": "log_completion"}
REP = ["cut_mw", "exchange_fidelity", "rms_exchange_gap", "negative_barrier"]
INTERACTIONS = [("cut_mw", "negative_barrier"), ("exchange_fidelity", "rms_exchange_gap"),
                ("longest", "single_link_share"), ("scale", "coefficient_fidelity"),
                ("contrast_load", "heavy_single_share"), ("cut_mw", "exchange_fidelity")]
CONTEXT = ["n_logical", "density", "logical_range", "load_cv", "step_mw",
           "dispatch_load_share", "load_factor", "n_generator"]
RATES = ["economic_win", "batch_feasible", "feasible_rate", "batch_optimal", "batch_1pct",
         "batch_5pct", "mean_intact", "intact_rate"]
OUTCOMES = RATES + ["mean_energy"]
SIGN = np.array([1]*len(RATES)+[-1])
TARGETS = ["economic_win", "batch_feasible", "batch_1pct", "gap_pct"]
POLICY = ["rule", "strength_multiplier", "precision_bits"]
BASE = ("ocean", 1., "12")


@dataclass
class Options:
    last_stage: int = 3
    final_model: str | None = None
    min_candidates: int = 6
    seed: int = 271828
    splits: int = 64
    permutations: int = 199
    bootstraps: int = 1000
    penalty: float = .05
    budgets: tuple = (5, 10, 25, 50, 100)
    draws: int = 10
    trees: int = 32


def markdown(df, limit=12):
    def row(values):
        return "| " + " | ".join(str(v) for v in values) + " |"
    if df.empty:
        return "No eligible observations."
    values = df.head(limit).round(4).fillna(value=np.nan)
    return "\n".join([row(values.columns), row(["---"]*len(values.columns)),
                      *(row("—" if pd.isna(v) else v for v in r)
                        for r in values.itertuples(index=False, name=None))])


class Report:
    def __init__(self, folder):
        self.root = folder
        self.root.mkdir(exist_ok=True, parents=True)
        self.notes = ["# DC-OPF embedding analysis\n"]
        self.start = perf_counter()

    def stage(self, i, title):
        self.folder = self.root / f"{i:02}_{STAGES[i]}"
        self.folder.mkdir(exist_ok=True)
        print(f"{i:02}  {title}", flush=True)
        self.notes.append(f"\n## {i}. {title}\n")

    def save(self, name, df, show=None, limit=12):
        path = self.folder / (name+".csv")
        df.to_csv(path, index=False)
        if show is not None:
            table = df if df.empty else df[show]
            self.notes.append(f"\n[{name.replace('_', ' ')}]({path.relative_to(self.root).as_posix()})\n")
            self.notes.append(markdown(table, limit)+"\n")
        return df

    def figure(self, name, fig):
        path = self.folder / (name+".png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.notes.append(f"\n![{name.replace('_',' ')}]({path.relative_to(self.root).as_posix()})\n")

    def note(self, text):
        self.notes.append(text.strip()+"\n")

    def finish(self):
        path = self.root / "summary.md"
        path.write_text("\n".join(self.notes), encoding="utf8")
        print(f"Finished in {perf_counter()-self.start:.0f}s. {path}", flush=True)


def bars(report, name, frame, label, metric, title):
    plot = frame.dropna(subset=[metric]).iloc[::-1]
    if plot.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(3, .34*len(plot)+1.2)), layout="constrained")
    ax.barh(plot[label], plot[metric], color=np.where(plot[metric] < 0, "#bb593e", "#167367"))
    ax.axvline(0, lw=.7, color="#455465")
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left")
    report.figure(name, fig)


def read_csv(path, **kwargs):
    try:
        return pd.read_csv(path, **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def problem_folds(frame):
    """A connected component covers grids with a common graph or base family."""
    groups = {k: k for k in frame.grid_family_id.unique()}
    for _, g in frame.groupby("graph_id"):
        merged = {groups[k] for k in g.grid_family_id.unique()}
        if len(merged) > 1:
            groups = {k: min(merged) if v in merged else v for k, v in groups.items()}
    return frame.grid_family_id.map(groups)


def baseline(df):
    return df.rule.eq(BASE[0]) & df.strength_multiplier.eq(BASE[1]) & df.precision_bits.eq(BASE[2])


def read_cycles(root, data, seeds, budget, cache):
    """Cache only the matched cycle labels. Never load read strings or physical arrays."""
    path = root / "cycles.csv"
    signature = [path.stat().st_size, path.stat().st_mtime_ns, seeds, budget,
                 data.study_id.iat[0], data.allocation_id.tolist()]
    tag = hashlib.sha256(json.dumps(["cycle_labels_v1",*signature]).encode()).hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / f"cycles_{tag}.npz"
    fields = ["best_feasible_eur_h", "feasible_rate", "mean_broken", "intact_rate",
              "mean_energy", "dispatch_break_mw", "batch_optimal", "batch_1pct", "batch_5pct"]
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            return {k: z[k] for k in fields}
    print("Reading compact columns from cycles.csv once.", flush=True)
    keys = ["allocation_id", "seed_index", "seed", "sampler_seed", "n_reads", "study_id"]
    values = {k: np.full((len(data), seeds), np.nan) for k in fields}
    streams = np.full((len(data), seeds, 2), -1, dtype=np.int64)
    index = pd.Index(data.allocation_id)
    for part in pd.read_csv(path, usecols=keys+fields, chunksize=25000):
        i = index.get_indexer(part.allocation_id)
        use = i >= 0
        if not use.any():
            continue
        i, p = i[use], part.loc[use]
        j = p.seed_index.to_numpy(int)
        if (not p.n_reads.eq(budget).all() or not p.study_id.eq(data.study_id.iat[0]).all()
                or j.min() < 0 or j.max() >= seeds or (streams[i, j, 0] >= 0).any()
                or len(np.unique(i*seeds+j)) != len(j)):
            raise ValueError("Mixed budgets, stale exports or duplicate cycle keys.")
        streams[i, j] = p[["seed", "sampler_seed"]].to_numpy(np.int64)
        for k in fields:
            values[k][i, j] = p[k].to_numpy(float)
    if (streams < 0).any():
        raise ValueError("Missing cycles. Finish or re-export the generator before analysis.")
    for ix in data.groupby("problem_id").indices.values():
        if len(np.unique(streams[ix[0],:,0])) != seeds:
            raise ValueError("Repeated seeds do not count as independent cycles.")
        if not (streams[ix] == streams[ix[0]]).all():
            raise ValueError("Mismatched streams across mappings or interventions.")
    for k, v in values.items():
        if k != "best_feasible_eur_h" and not np.isfinite(v).all():
            raise ValueError(f"Invalid cycle label {k}")
    if not np.allclose(np.isfinite(values["best_feasible_eur_h"]), values["feasible_rate"] > 0):
        raise ValueError("Feasibility and cost missingness disagree.")
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(out, **values)
    tmp.replace(file)
    return values


def load(root, cfg, report):
    report.stage(0, "Dataset and eligibility")
    if not (root/"study_settings.json").is_file():
        report.note("No generator export yet. Run dataset_generator.py in plan, pilot or full mode.")
        return None
    info = json.loads((root/"study_settings.json").read_text(encoding="utf8"))
    settings, seeds = info["settings"], int(info["requested_seeds"])
    designs = read_csv(root/"problems.csv")
    report.save("designs", designs.drop(columns=["optimum_eur_h", "continuous_cost_eur_h",
                                                 "continuous_lower_bound_eur_h", "precision_floor_pct"], errors="ignore"))
    report.save("inventory", designs.groupby(["split","status"]).size().reset_index(name="designs"),
                ["split", "status", "designs"])
    coverage = read_csv(root/"pool_coverage.csv")
    if len(coverage):
        report.save("pool_coverage", coverage)
        counts = coverage.assign(eligible_pool=coverage.selected.ge(cfg.min_candidates)).groupby("split").agg(
            grids=("network","nunique"),problems=("problem_id","nunique"),eligible_pools=("eligible_pool","sum"),
            logical_min=("n_logical","min"),logical_max=("n_logical","max"),selected=("selected","sum"),
            natural=("random_count","sum"),controls=("factorial","sum")).reset_index()
        report.save("planned_pools", counts, list(counts))
    report.note(f"Study {info['study_id']}. Mode {info['mode']}. {seeds} cycles of "
                f"{settings['reads']} reads requested per allocation. Classical SAFreezeout. "
                "Linked families are excluded. Holdout outcomes enter only a frozen final test.")
    (report.folder/"settings.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    if info["mode"] == "plan" or not (root/"candidates.csv").exists():
        report.note("Planning audit only. The sampled stages need completed candidates and cycles exports.")
        return None
    if cfg.final_model and (cfg.last_stage != 10 or info["mode"] != "full"):
        raise ValueError("Final testing requires stage 10 and a full generator export.")
    data = read_csv(root/"candidates.csv", dtype={"precision_bits": str})
    if data.empty:
        report.note("No sampled candidates.")
        return None
    data = data[data.split.isin(["development","holdout"] if cfg.final_model else ["development"])].copy()
    if data.empty or seeds < 2:
        report.note("Need development problems and at least two matched seeds.")
        return None
    keys = ["problem_id", "embedding_id", *POLICY]
    if (data.duplicated(keys).any() or data.allocation_id.duplicated().any()
            or not data.study_id.eq(info["study_id"]).all() or not data.n_seeds.eq(seeds).all()
            or not data.total_reads.eq(seeds*settings["reads"]).all() or not data.acceptable.eq(1).all()
            or data.n_logical.max() > settings["max_logical"]):
        raise ValueError("Stale or incomplete candidate export. Check generator coverage and rerun export.")
    data = data.sort_values(keys).reset_index(drop=True)
    data["family"] = problem_folds(data)
    for key in ["family","graph_id","embedding_id","problem_id"]:
        if data.groupby(key).split.nunique().max() > 1:
            raise ValueError(f"Development/holdout overlap in {key}")
    for k in [*TERMS,*CONTEXT]:
        if k not in data:
            data[k] = np.nan
    report.save("predictors", pd.DataFrame([dict(term=t, family=g, direction=s,
                tier="routing" if ROUTING[i] or t in ("mean_length","contact_load_rms") else "program",
                included_in_fits=FIT[i]) for i, (t,(g,s)) in enumerate(CAT.items())]))
    dev = data[data.split.eq("development")]
    if not len(dev):
        report.note("There are no sampled development grids.")
        return None
    base = dev[baseline(dev)]
    sizes = base.groupby(["network","problem_id"]).agg(
        mappings=("embedding_id","size"),natural=("cohort",lambda s:s.eq("random").sum()),
        chain_sets=("chain_set","nunique"),methods=("source_method","nunique")).reset_index()
    sizes["selected_eligible"] = sizes.mappings.ge(cfg.min_candidates)
    sizes["random_eligible"] = sizes.selected_eligible & sizes.natural.ge(min(4,cfg.min_candidates))
    report.save("observed_pools",sizes)
    report.save("development_methods",base.groupby(["source_method","variant","cohort"],dropna=False)
                .agg(mappings=("embedding_id","size"),problems=("problem_id","nunique"),
                     grids=("network","nunique")).reset_index())
    report.note(f"Development has {dev.network.nunique()} grids in {dev.family.nunique()} independent "
                f"groups, {len(dev):,} allocations, {len(dev)*seeds:,} cycles and "
                f"{len(dev)*seeds*settings['reads']:,} reads. {sizes.selected_eligible.sum()} problems "
                f"have at least {cfg.min_candidates} baseline mappings. {sizes.random_eligible.sum()} "
                f"also have at least {min(4,cfg.min_candidates)} random mappings. The remaining "
                "problems are excluded from natural-cohort scoring.")
    report.save("allocation_coverage", dev.groupby(POLICY).agg(
        mappings=("allocation_id","size"), problems=("problem_id","nunique"),
        grids=("network","nunique")).reset_index(), POLICY+["mappings","problems","grids"], 27)
    if len(coverage) and info["mode"] == "full":
        n = data[baseline(data)].groupby("problem_id").size()
        expected = coverage[coverage.split.isin(data.split.unique())].set_index("problem_id").selected
        if not n.reindex(expected.index, fill_value=0).eq(expected).all():
            raise ValueError("Baseline counts disagree with the planned cohort sizes.")
    cycles = read_cycles(root, data, seeds, settings["reads"], report.root/"cache")
    cost = cycles.pop("best_feasible_eur_h")
    cycles.update(batch_feasible=np.isfinite(cost).astype(float), mean_intact=1-cycles["mean_broken"])
    for k, v in cycles.items():
        if k != "mean_intact" and not np.allclose(v.mean(axis=1), data[k]):
            raise ValueError(f"Cycle export inconsistent with candidates for {k}")
    matched = read_csv(root/"matched_pairs.csv")
    return data, cycles, cost, matched, info


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def split_masks(seeds, limit, rng):
    """Distinct complementary partitions. Cap work for larger studies."""
    half = seeds // 2
    count = math.comb(seeds, half) // (2 if seeds % 2 == 0 else 1)
    if count <= limit:
        groups = [g for g in combinations(range(seeds), half) if seeds % 2 or g[0] == 0]
    else:
        groups = set()
        while len(groups) < limit:
            g = tuple(sorted(rng.choice(seeds, half, replace=False)))
            if seeds % 2 or g[0] == 0:
                groups.add(g)
        groups = sorted(groups)
    mask = np.zeros((len(groups), seeds), dtype=float)
    mask[np.arange(len(groups))[:, None], np.asarray(groups)] = 1
    return mask


def repeatability(y, masks):
    """Compare independent seed halves. Average ties and both selection directions."""
    halves = []
    for mask in (masks, 1-masks):
        scores = (mask / mask.sum(axis=1, keepdims=True)) @ y
        scores[:, :, :len(RATES)] = np.round(scores[:, :, :len(RATES)], 12)
        halves.append(scores * SIGN)
    a, b = halves
    ar, br = [rankdata(x, axis=0) - (len(y)+1)/2 for x in halves]
    rho = ratio((ar*br).sum(axis=0), np.sqrt((ar**2).sum(axis=0)*(br**2).sum(axis=0)))
    defined = np.isfinite(rho).sum(axis=0)

    def gain(train, test):
        best = train == train.max(axis=0)
        return ((test-test.mean(axis=0))*best).sum(axis=0) / best.sum(axis=0)

    return dict(half_rank_r=ratio(np.nansum(rho, axis=0), defined),
                defined_splits=defined, heldout_gain=((gain(a, b)+gain(b, a))/2).mean(axis=0))


def blocked_test(y, repeats, rng):
    """Under exchangeability within each seed, how unusual is the layout spread?"""
    n, k, m = y.shape
    z = y - y[:1]
    z -= z.mean(axis=0)
    observed = (z.sum(axis=1)**2).sum(axis=0)
    exceed = np.zeros(m, dtype=int)
    for start in range(0, repeats, 128):
        size = min(128, repeats-start)
        totals = np.zeros((size, n, m))
        indices = np.broadcast_to(np.arange(n), (size, n))
        for j in range(k):
            totals += z[rng.permuted(indices, axis=1), j]
        exceed += ((totals**2).sum(axis=1) >= observed*(1-1e-12)).sum(axis=0)
    return (exceed+1)/(repeats+1)


def decompose(y, masks):
    """Balanced layout x seed design with one observation per cell per outcome."""
    n, k, _ = y.shape
    z = y - y[0, 0]  # Preserve exact zeros for constant endpoints.
    z -= z.mean(axis=(0, 1))
    layout, seed = z.mean(axis=1), z.mean(axis=0)
    residual = z - layout[:, None] - seed
    noise = (residual**2).sum(axis=(0, 1))/((n-1)*(k-1))
    raw_layout = layout.var(axis=0, ddof=1) - noise/k
    raw_seed = seed.var(axis=0, ddof=1) - noise/n
    signal, shared = np.maximum(raw_layout, 0), np.maximum(raw_seed, 0)
    averages = y.mean(axis=1)
    lo, hi = np.quantile(averages, [.10, .90], axis=0)
    stats = pd.DataFrame(dict(
        outcome=OUTCOMES, layouts=n, seeds=k, grand_mean=y.mean(axis=(0, 1)),
        minimum=y.min(axis=(0, 1)), maximum=y.max(axis=(0, 1)), p90_minus_p10=hi-lo,
        flat=np.ptp(y, axis=(0, 1)) == 0,
        raw_layout_variance=raw_layout, raw_seed_variance=raw_seed, residual_variance=noise,
        layout_sd=np.sqrt(signal), common_seed_sd=np.sqrt(shared), residual_sd=np.sqrt(noise),
        paired_difference_se=np.sqrt(2*noise/k),
        single_cycle_share=ratio(signal, signal+shared+noise),
        paired_reliability=ratio(signal, signal+noise/k),
        apparent_gain=(averages*SIGN).max(axis=0) - (averages*SIGN).mean(axis=0),
        **repeatability(y, masks)))
    return stats


def economic_win(costs):
    """Matched chance of beating a uniform choice including self, with half credit for ties."""
    # Compare within one pool and seed. All failures tie below any feasible cost.
    order = np.where(np.isfinite(costs), -np.round(costs, 8), -np.inf)
    return (rankdata(order, axis=0) - .5) / len(costs)



def ranks(x):
    """Centered midranks in [-1,1]. Missing features have neutral scores."""
    a = np.asarray(x, float)
    scale = np.maximum(1., np.max(np.where(np.isfinite(a), abs(a), 0.), axis=0))
    r = rankdata(np.round(a/scale, 12), axis=0, nan_policy="omit")
    return np.nan_to_num((2*r-1)/np.maximum(1, np.isfinite(a).sum(axis=0))-1)


def rho(x, y):
    den = np.linalg.norm(x, axis=0)*np.linalg.norm(y)
    return ratio(x.T @ y, den)


def top(x):
    maximum = np.round(x, 12)
    choose = maximum == maximum.max(axis=0)
    return choose/choose.sum(axis=0)


@dataclass
class Pool:
    g: pd.DataFrame
    cost: np.ndarray
    y: np.ndarray
    scope: str

    @property
    def key(self):
        row = self.g.iloc[0]
        return dict(scope=self.scope, network=row.network, family=row.family, problem_id=row.problem_id)

    @property
    def x(self):
        return self.g[TERMS].to_numpy(float)*SIGNALS

    def target(self, name):
        if name == "gap_pct":
            return self.g.gap_pct.to_numpy(float)
        return self.y[:, :, OUTCOMES.index(name)].mean(axis=1)


def pools(data, cycles, costs, cfg, split="development"):
    base = data[baseline(data) & data.split.eq(split)]
    result = []
    for _, rows in base.groupby("problem_id"):
        if len(rows) < cfg.min_candidates:
            continue
        for scope, g in [("random", rows[rows.cohort.eq("random")]), ("selected", rows)]:
            if len(g) < (min(4, cfg.min_candidates) if scope == "random" else cfg.min_candidates):
                continue
            ix = g.index.to_numpy()
            win = economic_win(costs[ix])
            y = np.stack([win]+[cycles[k][ix] for k in OUTCOMES[1:]], axis=-1)
            result.append(Pool(g, costs[ix], y, scope))
    return result


def aggregate(detail, keys, metrics, cfg, *, tests=False):
    """Equal grids, equal problems within grid. Resample entire linked families."""
    group = detail.groupby(keys+["network","family"])[metrics].mean().reset_index()
    rows = []
    rng = np.random.default_rng(cfg.seed)
    for names, g in group.groupby(keys):
        row = dict(zip(keys, names if isinstance(names, tuple) else (names,)))
        family, idx = np.unique(g.family, return_inverse=True)
        weights = rng.multinomial(len(family), np.full(len(family), 1/len(family)),
                                  size=cfg.bootstraps)[:, idx]
        row.update(grids=len(g), families=len(family))
        for k in metrics:
            x = g[k].to_numpy(float)
            valid = np.isfinite(x)
            row[k] = np.nanmean(x) if valid.any() else np.nan
            row[k+"_grids"] = int(valid.sum())
            ci = [np.nan, np.nan]
            if g.loc[valid,"family"].nunique() >= 2:
                draws = ratio(weights[:, valid] @ x[valid], weights[:, valid].sum(axis=1))
                ci = np.nanquantile(draws, [.025,.975])
            row[k+"_lo"], row[k+"_hi"] = ci
        if tests:
            y = g.groupby("family")[metrics[0]].mean().dropna().to_numpy()
            nz = y[abs(y) > 1e-10]
            row["positive_families"] = int((nz > 0).sum())
            row["p"] = binomtest(row["positive_families"], len(nz)).pvalue if len(nz) else 1.
        rows.append(row)
    summary = pd.DataFrame(rows)
    if tests:
        summary["q"] = false_discovery_control(summary.p.to_numpy())
    return summary


def reliability(panel, cfg, report):
    report.stage(1, "Coverage, feature diversity and repeatability")
    rng = np.random.default_rng(cfg.seed)
    n = panel[0].y.shape[1]
    masks = split_masks(n, cfg.splits, rng)
    results, spread, joint, corr = [], [], [], []
    for p in panel:
        stats = decompose(p.y, masks)
        stats["p"] = blocked_test(p.y, cfg.permutations, rng)
        for k in sorted({1, n, *(x for x in [5,10,20,30] if x <= n)}):
            sig = stats.raw_layout_variance.clip(lower=0).to_numpy()
            stats[f"rel_{k}"] = ratio(sig, sig+stats.residual_variance.to_numpy()/k)
        results.append(stats.assign(**p.key))
        if p.scope == "selected":
            x = p.g[TERMS]
            quant = x.quantile([.1,.9])
            spread.append(pd.DataFrame(dict(**p.key, term=TERMS, valid=x.count().to_numpy(),
                          unique=x.nunique().to_numpy(), span=(quant.iloc[1]-quant.iloc[0]).to_numpy())))
            z = ranks(p.x)
            norm = np.linalg.norm(z, axis=0)
            corr.append(ratio(z.T@z, np.outer(norm, norm)))
            a = z[:, [TERMS.index(k) for k in REP]]
            for i, j in combinations(range(len(REP)), 2):
                joint.append(dict(**p.key, first=REP[i], second=REP[j],
                                  high_low=int(((a[:,i] >= .5) & (a[:,j] <= -.5)).sum()),
                                  low_high=int(((a[:,j] >= .5) & (a[:,i] <= -.5)).sum())))
    detail = pd.concat(results, ignore_index=True)
    detail["q"] = false_discovery_control(detail.p.to_numpy())
    report.save("by_problem", detail)
    report.save("spread", pd.concat(spread, ignore_index=True))
    report.save("opposing_quartiles", pd.DataFrame(joint))
    stack = np.asarray(corr)
    mean_corr = ratio(np.nansum(stack, axis=0), np.isfinite(stack).sum(axis=0))
    report.save("feature_correlations", pd.DataFrame(mean_corr, columns=TERMS).assign(term=TERMS))
    summary = detail.groupby(["scope","outcome","network"]).median(numeric_only=True)
    summary = summary.groupby(["scope","outcome"]).median().reset_index()
    report.save("median_reliability", summary, ["scope","outcome","paired_reliability","half_rank_r",
                "paired_difference_se"], 20)
    report.note("Entries are medians across grids of each grid's problem medians. Reliability estimates the share of paired mapping-mean variance attributable to "
                "repeatable mapping differences. Seed-count columns project the same noise model. "
                "Half-rank uses complementary seeds. Undefined correlations stay blank. The q column "
                "adjusts blocked permutation tests across outcomes and pools.")
    idx = [TERMS.index(k) for k in REP+["heavy_single_share","contrast_load","single_link_share"]]
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    im = ax.imshow(mean_corr[np.ix_(idx,idx)], vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(idx)), [TERMS[i] for i in idx], rotation=45, ha="right")
    ax.set_yticks(range(len(idx)), [TERMS[i] for i in idx])
    fig.colorbar(im, ax=ax, label="Mean within-problem Spearman correlation")
    report.figure("representative_correlations", fig)
    return detail


def variance(panel, detail, report):
    report.stage(2, "Where outcome variance comes from")
    rows, within = [], []
    # Exact descriptive partition under equal grid -> problem -> mapping -> seed weights.
    for scope in ["random","selected"]:
        pp = [p for p in panel if p.scope == scope]
        if not pp:
            continue
        for target in ["batch_feasible","feasible_rate","batch_1pct","mean_intact","gap_pct"]:
            blocks = []
            for p in pp:
                if target == "gap_pct":
                    ref = p.g.optimum_eur_h.iat[0]
                    if not ref:
                        continue
                    a = 100*(p.cost-ref)/abs(ref)
                else:
                    a = p.y[:, :, OUTCOMES.index(target)]
                use = np.isfinite(a)
                if not use.any():
                    continue
                average = a[use].mean()
                mapping = ratio(np.nansum(a,axis=1), use.sum(axis=1))
                layout = np.nansum((mapping-average)**2 * use.sum(axis=1))/use.sum()
                residual = np.nansum((a-mapping[:,None])**2)/use.sum()
                blocks.append(dict(network=p.key["network"], load=p.g.load_factor.iat[0],
                                   value=average, layout=layout, residual=residual))
            if not blocks:
                continue
            g = pd.DataFrame(blocks)
            weight = 1/g.groupby("network").value.transform("size")/g.network.nunique()
            m = g.groupby("network").value.transform("mean")
            l = g.groupby(["network","load"]).value.transform("mean")
            components = dict(grid=weight@(m-weight@g.value)**2, load_within_grid=weight@(l-m)**2,
                              formulation_within_load=weight@(g.value-l)**2,
                              mapping_mean=weight@g.layout, cycle_within_mapping=weight@g.residual)
            total = sum(components.values())
            for source, value in components.items():
                rows.append(dict(scope=scope, target=target, source=source, problems=len(g),
                                 variance=value, share_pct=100*value/total if total else np.nan))
        for name, g in detail[detail.scope.eq(scope)].groupby("outcome"):
            comps = ["raw_layout_variance", "raw_seed_variance","residual_variance"]
            v = g[comps].clip(lower=0).groupby(g.network).mean().mean()
            within.append(dict(scope=scope, outcome=name, **{k:100*x/v.sum() if v.sum() else np.nan
                                                           for k,x in v.items()}))
    report.save("nested_variance", pd.DataFrame(rows), ["scope","target","source","share_pct"], 10)
    report.save("crossed_variance_pct", pd.DataFrame(within), ["scope","outcome","raw_layout_variance",
                "raw_seed_variance","residual_variance"], 9)
    report.note("The first partition uses the uniform 12-bit, 1× baseline. It is ordered and descriptive. "
                "Cost gaps use feasible observations only. The mapping mean includes finite-seed noise. "
                "The second partition estimates mapping, common seed and residual components within "
                "problems, clipping negative variance estimates for shares. Residual includes mapping "
                "by seed interaction. Stage 8 separates programming factors on the crossed subset.")



def effects(costs, weights, optimum, control=None):
    """Each column of weights is a selection distribution. Baseline defaults to uniform."""
    n = len(costs)
    base = np.full(n, 1/n) if control is None else control
    valid = np.isfinite(costs)
    spend = np.where(valid, costs, 0.)
    win = economic_win(costs).mean(axis=1)
    success = weights.T @ valid
    cost = weights.T @ spend
    joint = success*(base @ valid)
    savings = ratio((success*(base @ spend)-cost*(base @ valid)).sum(axis=1), joint.sum(axis=1))
    change = weights.T-base
    gain = 100*change @ win
    feas = 100*change @ valid.mean(axis=1)
    near = (costs <= optimum+.01*abs(optimum)+1e-8).mean(axis=1)
    return dict(win_pp=gain, feasible_pp=feas, near_pp=100*change @ near,
                cost_component_pp=gain-.5*feas, joint_pct=100*joint.mean(axis=1),
                savings_eur_h=savings, gap_reduction_pct=100*savings/abs(optimum) if optimum else np.nan)


def mutual_info(x, y):
    """Descriptive dependence in quartile bins. Same-problem ranks, ties kept together."""
    a, b = np.floor((x+1)*2).clip(0,3).astype(int), np.floor((y+1)*2).clip(0,3).astype(int)
    codes = 16*np.arange(x.shape[1])+4*a+b[:,None]
    p = np.bincount(codes.ravel(), minlength=16*x.shape[1]).reshape(-1,4,4)/len(x)
    expected = p.sum(axis=1,keepdims=True)*p.sum(axis=2,keepdims=True)
    return (p*np.log2(np.divide(p, expected, out=np.ones_like(p), where=p>0))).sum(axis=(1,2))


def block_stats(pp, matrix, target):
    """Gram matrices for a centered ridge fit. Each grid has the same training weight."""
    records, gram = [], []
    for p in pp:
        y = p.target(target)
        ok = np.isfinite(y)
        if ok.sum() < 2:
            continue
        xy = np.column_stack([matrix(p)[ok], y[ok]])
        xy -= xy.mean(axis=0)
        gram.append(xy.T@xy / len(xy))
        records.append(p.key)
    keys = pd.DataFrame(records)
    if keys.empty:
        return None
    groups = keys.groupby("network").indices
    grid = pd.DataFrame([dict(network=k, family=keys.family.iat[ix[0]]) for k, ix in groups.items()])
    array = np.stack(gram)
    return grid, np.stack([array[ix].mean(axis=0) for ix in groups.values()])


def ridge(gram, cols, penalty):
    return np.linalg.solve(gram[np.ix_(cols,cols)]+penalty*np.eye(len(cols)), gram[cols,-1])


def subset_errors(block, subsets, penalty):
    """Out-of-family predictions evaluated via second moments, including the mean null."""
    grid, gram = block
    errors = np.empty((len(grid), len(subsets)))
    for ix in grid.groupby("family").indices.values():
        train = np.delete(gram, ix, axis=0).mean(axis=0)
        coef = np.zeros((len(subsets), len(train)))
        coef[:, -1] = -1.
        for j, cols in enumerate(subsets):
            if len(cols):
                coef[j, cols] = ridge(train, cols, penalty)
        errors[ix] = np.einsum("ij,kji->ki",coef,gram[ix] @ coef.T)
    return errors


def permutation_importance(pp, penalty):
    """Expected change in held-out MSE over all within-pool shuffles of one ridge input."""
    block = block_stats(pp, lambda p: ranks(p.x), "economic_win")
    if block is None or block[0].family.nunique() < 2:
        return np.full(len(TERMS), np.nan)
    grid, gram = block
    delta = np.zeros((len(grid),len(TERMS)))
    for ix in grid.groupby("family").indices.values():
        beta = np.zeros(len(TERMS))
        beta[FIT] = ridge(np.delete(gram,ix,axis=0).mean(axis=0),np.flatnonzero(FIT),penalty)
        xx = gram[ix,:-1,:-1]
        delta[ix] = 2*beta*(gram[ix,:-1,-1]-xx@beta+beta*xx.diagonal(axis1=1,axis2=2))
    return 100*ratio(delta.mean(axis=0),gram[:,-1,-1].mean())


def screen(panel, cfg, report):
    report.stage(3, "Which individual terms help selection?")
    details, curves, summary = [], [], []
    for p in panel:
        x = ranks(p.x)
        win = ranks(p.target("economic_win"))
        metrics = effects(p.cost, top(x), p.g.optimum_eur_h.iat[0])
        values = dict(rho=rho(x,win), mi_bits=mutual_info(x,win), varies=(x!=0).any(axis=0))
        for label in ["batch_feasible","batch_1pct","mean_intact"]:
            values[label+"_rho"] = rho(x, ranks(p.target(label)))
        gap = p.target("gap_pct")
        valid = np.isfinite(gap)
        values["gap_rho"] = rho(ranks(p.x[valid]), ranks(-gap[valid])) if valid.sum() >= 2 else np.nan
        details.append(pd.DataFrame(dict(**p.key, term=TERMS, **values, **metrics)))
        q = np.floor((x+1)*2).astype(int).clip(0,3)
        for i in range(4):
            hits = (q == i) & np.isfinite(p.x)
            counts = hits.sum(axis=0)
            row = dict(term=TERMS, quartile=i+1, count=counts, **p.key)
            for k in TARGETS[:3]:
                y = p.target(k)
                row[k+"_pp"] = 100*ratio((y-y.mean())@hits, counts)
            curves.append(pd.DataFrame(row))
    detail = report.save("by_problem", pd.concat(details,ignore_index=True))
    met = ["win_pp","feasible_pp","near_pp","cost_component_pp","joint_pct","savings_eur_h",
           "gap_reduction_pct","rho","mi_bits","batch_feasible_rho","batch_1pct_rho",
           "mean_intact_rho","gap_rho","varies"]
    for scope, rows in detail.groupby("scope"):
        table = aggregate(rows, ["term"], met, cfg, tests=True)
        imp = permutation_importance([p for p in panel if p.scope == scope], cfg.penalty)
        table["permutation_pp"] = table.term.map(dict(zip(TERMS,imp)))
        table["permutation_pp"] = table.permutation_pp.mask(table.term.isin(ALIASES))
        table["group"] = table.term.map(lambda x: CAT[x][0])
        table["direction"] = table.term.map(lambda x: CAT[x][1])
        table = table.sort_values("win_pp", ascending=False)
        report.save(scope+"_ranking", table, ["term","win_pp","win_pp_lo","win_pp_hi","feasible_pp",
                    "near_pp","savings_eur_h","q"], 10)
        summary.append(table.assign(scope=scope))
    curve = pd.concat(curves, ignore_index=True)
    keys = ["scope","term","quartile"]
    means = curve.groupby(keys+["network"])[[c for c in curve if c.endswith("_pp")]].mean()
    report.save("response_curves", means.groupby(keys).mean().reset_index())
    # Restrict opponents and ranks to the same generator to expose method confounding.
    within = []
    for p in panel:
        for method,ix in p.g.groupby("source_method").indices.items():
            if len(ix)<4:
                continue
            x = ranks(p.x[ix])
            win = ranks(economic_win(p.cost[ix]).mean(axis=1))
            delta = effects(p.cost[ix],top(x),p.g.optimum_eur_h.iat[0])
            within.append(pd.DataFrame(dict(**p.key,method=method,term=TERMS,n=len(ix),
                                           rho=rho(x,win),**delta)))
    if within:
        by_method = pd.concat(within,ignore_index=True)
        labels = ["scope","method","term"]
        metric = ["rho","win_pp","feasible_pp","near_pp","savings_eur_h"]
        grid = by_method.groupby(labels+["network"])[metric].mean()
        report.save("within_method",grid.groupby(labels).mean().assign(
            grids=grid.groupby(labels).size()).reset_index())
    primary = summary[0].head(12)
    bars(report, primary.scope.iat[0]+"_selection", primary, "term","win_pp",
         "Economic win gain vs uniform choice (percentage points)")
    report.note("Random means the natural cohort. Selected includes targeted contrasts and is a "
                "sensitivity analysis. Within-method comparisons require four proposals of one origin. "
                "Positive changes favor the signed score. Gap correlation "
                "favors smaller gaps. Wins compare cheapest feasible costs per matched seed, with "
                "half credit for ties. Near means within 1% of the discrete optimum. Savings require "
                "joint success. Missing feature values receive neutral ranks. Constant scores split "
                "ties. Quartile MI is descriptive and biased upward in small samples. Permutation "
                "importance is the increase in held-out ridge error as a percentage of null error. "
                "Intervals resample linked families. Two-sided sign tests use family-average gains, "
                "with Benjamini–Hochberg q values across terms within each pool. These are exploratory.")



def concepts(panel, cycles, cfg, report):
    report.stage(4, "Agreement with physical references")
    rows, links = [], []
    for p in panel:
        ix = p.g.index.to_numpy()
        refs = {name: p.target(t) if t == "mean_intact" else p.g[t].to_numpy(float)
                for name,t in REFERENCES.items()}
        refs["dispatch_integrity"] = -cycles["dispatch_break_mw"][ix].mean(axis=1)
        for name, ref in refs.items():
            ok = np.isfinite(ref)
            if ok.sum() < 2:
                continue
            r = ranks(ref[ok])
            association = rho(ranks(p.x[ok]),r)
            if REFERENCES.get(name) in TERMS:
                association[TERMS.index(REFERENCES[name])] = np.nan
            rows.append(pd.DataFrame(dict(**p.key, reference=name, term=TERMS, rho=association)))
            for other, y in {**refs, **{k:p.target(k) for k in TARGETS[:3]}}.items():
                if name == other:
                    continue
                both = ok & np.isfinite(y)
                if both.sum() < 3:
                    continue
                u, v = ranks(ref[both]), ranks(y[both])
                links.append(dict(**p.key, first=name, second=other,
                                  rho=float(rho(u,v)), high_low_pct=100*np.mean((u>=.5)&(v<=-.5))))
        # Check outcome association without reusing one batch for both sides.
        for a,b in [(slice(None,None,2),slice(1,None,2)), (slice(1,None,2),slice(None,None,2))]:
            u = ranks(1-cycles["mean_broken"][ix,a].mean(axis=1))
            v = ranks(economic_win(p.cost[:,b]).mean(axis=1))
            links.append(dict(**p.key, first="integrity", second="independent_seed_win",
                              rho=float(rho(u,v)), high_low_pct=100*np.mean((u>=.5)&(v<=-.5))))
    detail = pd.concat(rows, ignore_index=True)
    stats = aggregate(detail, ["scope","reference","term"],["rho"],cfg)
    stats = stats.sort_values("rho", ascending=False)
    report.save("proxy_alignment", stats)
    report.save("leading_proxies",stats[stats.scope.eq("random")].groupby("reference").head(2),
                ["reference","term","rho","rho_lo","rho_hi","rho_grids"])
    relations = aggregate(pd.DataFrame(links),["scope","first","second"],["rho","high_low_pct"],cfg)
    report.save("reference_links",relations)
    win = relations[relations.second.isin(["economic_win","independent_seed_win"])]
    report.save("economic_links",win,["scope","first","second","rho","high_low_pct"],14)
    report.note("Measured integrity is one minus the mean broken fraction. Dispatch integrity is "
                "negative MW exposed to broken dispatch chains. Independent-seed comparisons swap "
                "even and odd seed indices. Other references use aligned exchange error, model "
                "thermal preference and frozen-neighbour reversal probability. Agreement with a "
                "formula alone cannot verify sampled trajectories or establish mediation.")


def resample_grid(grid, cfg):
    unique, idx = np.unique(grid.family, return_inverse=True)
    rng = np.random.default_rng(cfg.seed)
    draw = rng.multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=cfg.bootstraps)
    draws = draw[:,idx]
    return np.vstack([np.full(len(grid),1/len(grid)),draws/draws.sum(axis=1,keepdims=True)])


def estimate(values, name):
    x = np.asarray(values)
    low, high = np.nanquantile(x[1:], [.025,.975]) if np.isfinite(x[1:]).any() else (np.nan,np.nan)
    return {name:x[0], name+"_lo":low, name+"_hi":high}


def contributions(panel, cfg, report):
    report.stage(5, "Predictable variation by feature family")
    subsets, rows, by_grid = [], [], []
    n = len(GROUPS)
    masks = range(1 << n)
    indices = [np.flatnonzero(FIT & ((mask & (1 << FAMILY)) != 0)) for mask in masks]
    for scope in ["random","selected"]:
        pp = [p for p in panel if p.scope == scope]
        for target in TARGETS:
            block = block_stats(pp, lambda p: ranks(p.x), target)
            if block is None or block[0].family.nunique() < 2:
                continue
            grids, _ = block
            errors = subset_errors(block, indices, cfg.penalty)
            if not errors[:,0].sum():
                continue
            by_grid.append(grids.assign(scope=scope,target=target,baseline_mse=errors[:,0],
                                         full_mse=errors[:,-1]))
            losses = resample_grid(grids,cfg) @ errors
            r2 = 100*(1-ratio(losses, losses[:,[0]]))
            for m in masks:
                label = "+".join(g for i,g in enumerate(GROUPS) if (1<<i)&m) or "mean"
                subsets.append(dict(scope=scope,target=target,mask=m,terms=label,
                                    **estimate(r2[:,m],"r2_pct")))
            check = np.zeros(len(r2))
            for i, group in enumerate(GROUPS):
                bit = 1 << i
                phi = sum((r2[:,m|bit]-r2[:,m])/(n*math.comb(n-1,m.bit_count()))
                          for m in masks if not m&bit)
                check += phi
                rows.append(dict(scope=scope, target=target, group=group, grids=len(grids),
                                 standalone_pct=r2[0,bit], full_pct=r2[0,-1],
                                 **estimate(phi,"shapley_pp"),
                                 **estimate(r2[:,-1]-r2[:,(1<<n)-1-bit],"drop_pp")))
            if not np.allclose(check,r2[:,-1], equal_nan=True):
                raise RuntimeError("Shapley allocation failed its sum check.")
    all_fits = report.save("subsets",pd.DataFrame(subsets))
    if rows:
        # Geometry and contacts are the first two groups in GROUPS.
        structural = (1 << FAMILIES.index("geometry")) | (1 << FAMILIES.index("contacts"))
        selected = all_fits[all_fits["mask"].isin([structural,(1<<n)-1-structural,(1<<n)-1])].copy()
        selected["predictors"] = selected["mask"].map({structural:"geometry + contacts",
                                (1<<n)-1-structural:"four concepts",(1<<n)-1:"all six groups"})
        report.save("concepts_vs_structure",selected[selected.scope.eq("random")],
                    ["target","predictors","r2_pct","r2_pct_lo","r2_pct_hi"])
        report.save("heldout_error",pd.concat(by_grid))
        table = report.save("contributions",pd.DataFrame(rows))
        main = table[table.target.eq("economic_win")]
        report.save("economic_attribution", main, ["scope","group","full_pct","standalone_pct",
                    "drop_pp","shapley_pp","shapley_pp_lo","shapley_pp_hi"])
        bars(report,"contributions",main[main.scope.eq("random")],"group","shapley_pp",
             "Contribution to held-out economic R² (percentage points)")
    report.note("All 64 subsets use the same fixed-penalty ridge model and leave out connected "
                "grid families. R² compares to the within-problem mean. Drop is full minus the "
                "fit without that group. Shapley shares overlapping predictive information, "
                "can be negative and is not causal. Gap R² uses conditional mean cost gaps. "
                "Intervals keep fitted predictions fixed. Flat targets and single-family panels "
                "have no estimable out-of-family attribution.")


def moderators(p):
    # Fixed physical scaling avoids deriving preprocessing constants from test grids.
    c = p.g.iloc[0]
    return np.nan_to_num(np.array([c.n_logical/25-1, 2*c.density-1,
           np.log10(max(1.,c.logical_range))/4-1, c.load_cv-1, (c.step_mw-7.5)/2.5,
           2*c.dispatch_load_share-1, (c.load_factor-1)*10, c.n_generator/5-1]))


def extensions(panel, cfg, report, contextual):
    stage = 7 if contextual else 6
    report.stage(stage,"Problem-conditioned prediction" if contextual else "Interactions and trade-offs")
    pp = [p for p in panel if p.scope=="random"]
    if not pp:
        report.note("No eligible random pools.")
        return
    terms = list(product(REP+["contrast_load","heavy_single_share","contact_contrast","single_link_share"],CONTEXT)) if contextual else INTERACTIONS
    features, bins = {}, []
    for p in pp:
        z = ranks(p.x)
        base = z[:,FIT]
        ext = []
        for a,b in terms:
            x = z[:,TERMS.index(a)]
            other = moderators(p)[CONTEXT.index(b)] if contextual else z[:,TERMS.index(b)]
            v = x*other
            ext.append(v-v.mean())
            if not contextual:
                for lo in range(3):
                    for hi in range(3):
                        use = (((x+1)*1.5).astype(int)==lo) & (((other+1)*1.5).astype(int)==hi)
                        if use.any():
                            bins.append(dict(**p.key, first=a,second=b,x=lo,y=hi,n=use.sum(),
                                             win_pp=100*(p.target("economic_win")[use].mean()-.5)))
        features[p.g.problem_id.iat[0]] = np.column_stack([base,*ext])
    if bins:
        table = report.save("surfaces_by_problem",pd.DataFrame(bins))
        keys = ["first","second","x","y"]
        means = table.groupby(keys+["network"]).win_pp.mean().groupby(keys).mean().reset_index()
        report.save("surfaces",means)
        fig, axes = plt.subplots(2,3,figsize=(12,6),layout="constrained")
        for ax,(a,b) in zip(axes.flat,terms):
            mat = np.full((3,3),np.nan)
            for row in means[means["first"].eq(a)&means.second.eq(b)].itertuples():
                mat[row.y,row.x] = row.win_pp
            ax.imshow(mat, origin="lower", cmap="RdBu", vmin=-15, vmax=15)
            ax.set(xlabel=a,ylabel=b,xticks=[0,1,2],yticks=[0,1,2])
            for i,j in zip(*np.where(np.isfinite(mat))):
                ax.text(j,i,f"{mat[i,j]:+.1f}",ha="center",va="center",
                        color="white" if abs(mat[i,j])>9 else "black")
        report.figure("joint_tertiles",fig)
    else:
        desc = []
        for p in pp:
            for term in REP+["contrast_load","heavy_single_share","contact_contrast","single_link_share"]:
                desc.append(dict(**p.key,term=term,**p.g.iloc[0][CONTEXT].to_dict(),
                                 rho=float(rho(ranks(p.x[:,TERMS.index(term)]),
                                               ranks(p.target("economic_win"))))))
        report.save("conditional_links",pd.DataFrame(desc))
    stats = []
    cols = np.arange(FIT.sum())
    sets = [cols]+[np.r_[cols,len(cols)+k] for k in range(len(terms))]
    sets.append(np.arange(len(cols)+len(terms)))
    for name in TARGETS[:3]:
        block = block_stats(pp,lambda p: features[p.g.problem_id.iat[0]],name)
        if block is None or block[0].family.nunique()<2:
            continue
        grids, gram = block
        boot = resample_grid(grids,cfg)
        errors = boot @ subset_errors(block,sets,cfg.penalty)
        null = boot @ gram[:,-1,-1]
        if null[0]<=0:
            continue
        for k,(a,b) in enumerate(terms+[("all","all")],1):
            gain = 100*ratio(errors[:,0]-errors[:,k],null)
            stats.append(dict(target=name,first=a,second=b,**estimate(gain,"increment_pp")))
    table = pd.DataFrame(stats)
    if len(table):
        table = table.sort_values("increment_pp",ascending=False)
    report.save("incremental_r2",table,["target","first","second","increment_pp",
                "increment_pp_lo","increment_pp_hi"],8)
    report.note("Each added product competes against the same additive ridge baseline on random "
                "cohorts. Positive increments improve prediction on unseen families. All means "
                "all listed products together. These exploratory contrasts share data. Surface "
                "bins run from low to high favorable rank. Missing cells lack observations.")



def paired(data, cycles, cost, left, right):
    """Compare the left intervention with the right on identical seed indices."""
    a,b = cost[left],cost[right]
    valid = np.isfinite(a)&np.isfinite(b)
    x,y = np.where(np.isfinite(a),a,np.inf).round(8),np.where(np.isfinite(b),b,np.inf).round(8)
    gains = 50*((x<y).mean(axis=1)-(x>y).mean(axis=1))
    result = data.loc[left][["network","family","problem_id"]].reset_index(drop=True)
    result["win_pp"] = gains
    result["joint_pct"] = 100*valid.mean(axis=1)
    result["savings_eur_h"] = ratio(np.nansum(b-a,axis=1),valid.sum(axis=1))
    result["savings_pct"] = 100*ratio(result.savings_eur_h.to_numpy(),abs(data.loc[left,'optimum_eur_h'].to_numpy()))
    for col,key in [("batch_feasible","feasible_pp"),("batch_1pct","near_pp"),
                    ("mean_intact","intact_pp"),("dispatch_break_mw","broken_mw")]:
        result[key] = (cycles[col][left]-cycles[col][right]).mean(axis=1)*(1 if key=="broken_mw" else 100)
    result["cost_pp"] = gains-.5*result.feasible_pp
    for col in ["exchange_fidelity","scale","log_completion","thermal_preference","aligned_probability"]:
        result[col+"_change"] = data.loc[left,col].to_numpy(float)-data.loc[right,col].to_numpy(float)
    return result


PAIRED = ["win_pp","feasible_pp","near_pp","cost_pp","savings_eur_h","savings_pct","joint_pct",
          "intact_pp","broken_mw","exchange_fidelity_change","scale_change",
          "log_completion_change","thermal_preference_change","aligned_probability_change"]


def paired_table(detail, keys, cfg, report, name, limit=10):
    report.save(name+"_detail",detail)
    by_problem = detail.groupby(keys+["problem_id","network","family"])[PAIRED].mean().reset_index()
    summary = aggregate(by_problem,keys,PAIRED,cfg,tests=True)
    return report.save(name,summary,keys+["win_pp","win_pp_lo","win_pp_hi","feasible_pp",
                       "near_pp","savings_eur_h","q"],limit)


def matched_experiments(dev, cycles, costs, matched, cfg, report):
    if matched.empty:
        report.note("No matched-pair ledger.")
        return
    base = dev[baseline(dev)]
    lookup = {(row.problem_id,row.embedding_id):row.Index for row in base.itertuples()}
    rows = []
    for m in matched.itertuples():
        a,b = lookup.get((m.problem_id,m.low_id)),lookup.get((m.problem_id,m.high_id))
        if a is None or b is None:
            continue
        if m.same_chains and base.at[a,"chain_set"] != base.at[b,"chain_set"]:
            raise ValueError("Invalid chain-set match")
        if CAT[m.target][1] > 0:
            a,b = b,a
        rows.append(dict(left=a,right=b,concept=m.concept,target=m.target,pair_id=m.pair_id,
                        rank_gap=m.rank_gap,max_other_gap=m.max_other_gap,same_method=m.same_method,
                        same_chains=m.same_chains,other_gaps=m.other_gaps))
    if not rows:
        report.note("No complete matched pairs at the requested seed budget.")
        return
    pairs = pd.DataFrame(rows)
    left,right = pairs.left.to_numpy(),pairs.right.to_numpy()
    detail = paired(dev,cycles,costs,left,right)
    pairs["preferred_id"] = dev.loc[left,"embedding_id"].to_numpy()
    pairs["other_id"] = dev.loc[right,"embedding_id"].to_numpy()
    pairs["disagreement"] = ((dev.loc[left,"cut_mw"].to_numpy()-dev.loc[right,"cut_mw"].to_numpy())*
                             (dev.loc[left,"dispatch_contrast_mw"].to_numpy()-
                              dev.loc[right,"dispatch_contrast_mw"].to_numpy()) < 0)
    detail = pd.concat([detail,pairs.drop(columns=["left","right"])],axis=1)
    paired_table(detail,["concept","target"],cfg,report,"matched_pairs")
    report.save("balance", detail.groupby(["concept","target"]).agg(
        pairs=("rank_gap","size"),problems=("problem_id","nunique"),median_gap=("rank_gap","median"),
        median_imbalance=("max_other_gap","median"),same_method=("same_method","mean"),
        site_cut_disagreements=("disagreement","sum")).reset_index())
    strict = detail[(detail.max_other_gap <= .2) | (detail.concept.eq("fixed_chains")&detail.disagreement)]
    if len(strict):
        paired_table(strict,["concept","target"],cfg,report,"sensitivity_pairs",5)


def factorial_variance(dev, cycles, complete, levels, report):
    """Orthogonal variance decomposition across the 27 settings on complete mappings."""
    components, interactions = [], []
    for pid, group in complete.groupby("problem_id"):
        ordered = group.set_index(["embedding_id",*POLICY])["row"]
        ids = ordered.reindex(pd.MultiIndex.from_product([group.embedding_id.unique(),*levels])).to_numpy(int)
        shape = (group.embedding_id.nunique(),*map(len,levels),-1)
        tag = dict(problem_id=pid,network=group.network.iat[0],family=group.family.iat[0])
        dims = ["mapping","allocation","strength","precision"]
        for target in ["batch_feasible","batch_1pct","mean_intact","feasible_rate"]:
            original = cycles[target][ids].reshape(shape)
            mean = original.mean(axis=-1)
            total = float(original.var())
            if total <= 1e-20:
                continue
            # Each marginal variance contains all lower-order subsets.
            parts = {}
            for size in range(1,5):
                for sel in combinations(range(4),size):
                    rest = tuple(i for i in range(4) if i not in sel)
                    v = mean.mean(axis=rest).var() if rest else mean.var()
                    parts[sel] = max(0.,v-sum(val for key,val in parts.items() if set(key)<=set(sel)))
                    components.append(dict(**tag, target=target, factor=" × ".join(dims[k] for k in sel),
                                           share_pct=100*parts[sel]/total))
            residual = original.var(axis=-1).mean()
            components.append(dict(**tag,target=target,factor="within cell seeds",share_pct=100*residual/total))
            if not np.isclose(sum(parts.values())+residual,total):
                raise ValueError("Incomplete factorial decomposition")
            # Average over the third factor before calculating a difference of differences.
            for i,j in combinations(range(3),2):
                table = mean.mean(axis=(0, 1+next(k for k in range(3) if k not in (i,j))))
                ai,aj = levels[i].index(BASE[i]),levels[j].index(BASE[j])
                for u,v in product(range(len(levels[i])),range(len(levels[j]))):
                    if u!=ai and v!=aj:
                        effect = table[u,v]-table[ai,v]-table[u,aj]+table[ai,aj]
                        interactions.append(dict(**tag,target=target,first=POLICY[i],second=POLICY[j],
                            first_level=str(levels[i][u]),second_level=str(levels[j][v]),effect_pp=100*effect))
    if components:
        frame = report.save("factorial_by_problem",pd.DataFrame(components))
        keys = ["target","factor"]
        summary = frame.groupby(keys+["network"]).share_pct.mean().groupby(keys).mean().reset_index()
        report.save("factorial_variance",summary.sort_values("share_pct",ascending=False),
                    ["target","factor","share_pct"],10)
    if interactions:
        frame = report.save("factorial_interactions",pd.DataFrame(interactions))
        keys = ["target","first","second","first_level","second_level"]
        result = frame.groupby(keys+["network"]).effect_pp.mean().groupby(keys).mean()
        report.save("interaction_means",result.reset_index())


def controls(data, cycles, cost, matched, info, cfg, report):
    report.stage(8,"Matched assignments and controlled interventions")
    dev = data[data.split.eq("development")]
    matched_experiments(dev,cycles,cost,matched,cfg,report)
    arms = dev[dev.controlled.eq(1)].copy()
    arms["row"] = arms.index
    keys = ["problem_id","embedding_id"]
    levels = [list(info["settings"][k]) for k in ("splits","strengths","precision_bits")]
    levels[2] = list(map(str,levels[2]))
    n = math.prod(map(len,levels))
    if not set(arms[POLICY].itertuples(index=False,name=None)) <= set(product(*levels)):
        raise ValueError("Unexpected programming combination")
    counts = arms.groupby(keys).size()
    report.save("factorial_coverage",counts.rename("arms").reset_index())
    complete = arms[arms.groupby(keys).row.transform("size").eq(n)]
    report.note(f"{(counts==n).sum()} of {len(counts)} development controls have all {n} settings. "
                "Pair effects compare the hypothesized better score with the other assignment. "
                "Fixed chains hold the physical sets constant. Matching leaves residual differences. "
                "The sensitivity subset requires a maximum competing rank gap of 0.20 or a "
                "fixed-chain disagreement between site and cut scores.")
    if complete.empty:
        return
    factorial_variance(dev,cycles,complete,levels,report)
    ref = complete[baseline(complete)].set_index(keys).row
    other = complete[~baseline(complete)]
    left = other.row.to_numpy()
    right = ref.reindex(pd.MultiIndex.from_frame(other[keys])).to_numpy(int)
    compare = paired(data,cycles,cost,left,right)
    compare[POLICY] = other[POLICY].to_numpy()
    paired_table(compare,POLICY,cfg,report,"vs_default",5)
    results, reranking = [], []
    for i, factor in enumerate(POLICY):
        fixed = keys+[x for x in POLICY if x!=factor]
        for new in levels[i]:
            if new==BASE[i]:
                continue
            a = complete[complete[factor].eq(new)]
            before = complete[complete[factor].eq(BASE[i])].set_index(fixed).row
            b = before.reindex(pd.MultiIndex.from_frame(a[fixed])).to_numpy(int)
            delta = paired(data,cycles,cost,a.row.to_numpy(),b)
            delta["factor"],delta["setting"] = factor,str(new)
            delta["embedding_id"] = a.embedding_id.to_numpy()
            delta["before_fidelity"] = data.loc[b,"exchange_fidelity"].to_numpy()
            delta["single_link_share"] = a.single_link_share.to_numpy()
            delta["contrast_load"] = a.contrast_load.to_numpy()
            delta["contact_contrast"] = a.contact_contrast.to_numpy()
            results.append(delta)
            # Same mappings, same seeds, one factor changed. Compare mapping order in each cell.
            for _, ix in a.groupby(["problem_id",*[k for k in POLICY if k!=factor]]).indices.items():
                if len(ix)<3:
                    continue
                new_id = a.row.to_numpy()[ix]
                old_id = b[ix]
                after = economic_win(cost[new_id]).mean(axis=1)
                prior = economic_win(cost[old_id]).mean(axis=1)
                u,v = np.triu_indices(len(ix),1)
                cross = (after[u]-after[v]).round(12)*(prior[u]-prior[v]).round(12)
                meta = a.iloc[ix[0]][["network","family","problem_id",*POLICY]].to_dict()
                reranking.append(dict(**meta, factor=factor,setting=str(new),mappings=len(ix),
                                 rank_r=float(rho(ranks(prior),ranks(after))),
                                 untied_pairs=int(np.count_nonzero(cross)),
                                 reversal_pct=100*(cross<0).sum()/np.count_nonzero(cross)
                                 if cross.any() else np.nan))
    if reranking:
        rows = report.save("reranking_by_cell",pd.DataFrame(reranking))
        keys = ["factor","setting"]
        means = rows.groupby(keys+["problem_id","network","family"])[["rank_r","reversal_pct"]].mean()
        report.save("reranking",aggregate(means.reset_index(),keys,["rank_r","reversal_pct"],cfg),
                    keys+["rank_r","rank_r_grids","reversal_pct"])
    if results:
        frame = pd.concat(results,ignore_index=True)
        paired_table(frame,["factor","setting"],cfg,report,"factor_effects")
        changes = []
        for (factor, setting, pid),g in frame.groupby(["factor","setting","problem_id"]):
            by_layout = g.groupby("embedding_id").mean(numeric_only=True)
            for term in ("contrast_load","single_link_share","contact_contrast","before_fidelity"):
                x = by_layout[term].to_numpy()
                if len(x)>=3 and np.isfinite(x).all():
                    changes.append(dict(problem_id=pid,network=g.network.iat[0],family=g.family.iat[0],
                        factor=factor,setting=setting,term=term,
                        gain_rho=float(rho(ranks(x),ranks(by_layout.win_pp)))))
        report.save("factor_by_mapping",pd.DataFrame(changes))
    report.note("Each factor effect changes one setting from baseline at fixed other settings, "
                "before averaging over those settings. Infinite precision disables DAC rounding. "
                "Interaction estimates are differences of differences from baseline levels. "
                "Factorial shares describe observed variation including finite-seed noise. "
                "Reversal is the percentage of untied mapping pairs changing order by economic "
                "win. It includes sampling noise. Nominal-load controls are a separate experiment.")


# Fixed benchmark panel. All transformations use candidate ranks within the current budget.
SHORT = ["n_physical","longest","length_mw","contrast_load","heavy_single_share",
         "single_link_share","dispatch_contrast_mw","scale",*REP]
LINEAR = ["routing_ridge","ridge","elastic_net","additive","quadratic","context","pairwise"]
BENCHMARKS = ["uniform","compact","shortest","minorminer","contact_pair","cut_mw"]
LEARNED = [*LINEAR,"forest","boosting"]


def bases(z, context):
    """All coefficients refer to favorable signed midranks. Center functions per pool."""
    names = list(np.array(TERMS)[FIT])
    x = z[:,FIT]
    small = z[:,[TERMS.index(k) for k in SHORT]]
    result = {"ridge":(x,names), "routing_ridge":(z[:,ROUTING], list(np.array(TERMS)[ROUTING]))}
    for mode in ("additive","quadratic","context"):
        if mode == "additive":
            extra = {f"max({t}-({k}),0)":np.maximum(small[:,i]-k,0)
                     for i,t in enumerate(SHORT) for k in (-.5,0,.5)}
        elif mode == "quadratic":
            extra = {f"{t}*{u}":small[:,i]*small[:,j]
                     for i,t in enumerate(SHORT) for j,u in enumerate(SHORT) if j>=i}
        else:
            extra = {f"{t}*{u}":small[:,i]*context[j]
                     for i,t in enumerate(SHORT) for j,u in enumerate(CONTEXT)}
        a = np.column_stack(list(extra.values()))
        result[mode] = (np.column_stack([x,a-a.mean(axis=0)]), names+list(extra))
    return result


def sparse_fit(gram, penalty):
    """Proximal gradient for squared loss plus L2 and L1 regularization."""
    h = gram[:-1,:-1]+penalty*np.eye(len(gram)-1)
    b = gram[:-1,-1]
    step = 1/np.linalg.eigvalsh(h)[-1]
    w = np.zeros_like(b)
    for _ in range(2000):
        u = w-step*(h@w-b)
        update = np.sign(u)*np.maximum(abs(u)-step*penalty/20,0)
        if np.max(abs(update-w)) < 1e-8:
            break
        w = update
    return w


def ranking_fit(pairs, penalty):
    from scipy.special import expit
    d, y, w = [np.concatenate(a) for a in zip(*pairs)]

    def objective(beta):
        u = d@beta
        loss = w@(np.logaddexp(0,u)-y*u)+.5*penalty*(beta@beta)
        return loss, d.T@(w*(expit(u)-y))+penalty*beta

    result = minimize(objective,np.zeros(d.shape[1]),jac=True,method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Pairwise fit failed: {result.message}")
    return result.x


def grow(x, y, weights, depth, rng=None):
    """Small regression tree. Fixed rank cutpoints keep the benchmark reproducible."""
    value = float(np.average(y,weights=weights))
    if depth == 0 or len(y)<8 or np.ptp(y)<1e-12:
        return value
    cols = np.arange(x.shape[1])
    if rng is not None:
        cols = rng.choice(cols,int(np.sqrt(len(cols))),replace=False)
    cuts = np.array([-.5,0.,.5])
    mask = (x[:,cols,None] <= cuts).reshape(len(x),-1)
    mass = weights@mask/weights.sum()
    gain = ratio(((weights*(y-value))@mask)**2,mass*(1-mass))
    count = mask.sum(axis=0)
    gain[(count<3)|(count>len(y)-3)] = np.nan
    if not np.isfinite(gain).any():
        return value
    index = np.nanargmax(gain)
    take = mask[:,index]
    return (cols[index//3],cuts[index%3],
            *(grow(x[m],y[m],weights[m],depth-1,rng) for m in (take,~take)))


def predict_tree(tree, x):
    if isinstance(tree,float):
        return tree
    col,cut,left,right = tree
    return np.where(x[:,col]<=cut,predict_tree(left,x),predict_tree(right,x))


def train(pp, cfg):
    """Train solely on natural cohorts, with equal total weight per network."""
    rng = np.random.default_rng(cfg.seed)
    networks = pd.Series([p.key["network"] for p in pp]).value_counts()
    grams, pairs, rows = {}, [], []
    for p in pp:
        n, name = len(p.g), p.key["network"]
        weight = 1/(len(networks)*networks[name])
        y = p.target("economic_win")-.5
        z = ranks(p.x)
        design = bases(z,moderators(p))
        for method,(x,labels) in design.items():
            xy = np.column_stack([x,y])
            grams[method] = grams.get(method,0)+weight/n*(xy.T@xy)
        u,v = np.triu_indices(n,1)
        if len(u)>512:
            ids = rng.choice(len(u),512,replace=False)
            u,v = u[ids],v[ids]
        costs = np.where(np.isfinite(p.cost),p.cost.round(8),np.inf)
        target = ((costs[u]<costs[v])+.5*(costs[u]==costs[v])).mean(axis=1)
        x = design["ridge"][0]
        pairs.append((x[u]-x[v],target,np.full(len(u),weight/len(u))))
        rows.append(np.column_stack([z[:,[TERMS.index(k) for k in SHORT]],y,np.full(n,weight/n)]))
    coef = {k:ridge(g,np.arange(len(g)-1),cfg.penalty) for k,g in grams.items()}
    coef["elastic_net"] = sparse_fit(grams["ridge"],cfg.penalty)
    coef["pairwise"] = ranking_fit(pairs,cfg.penalty)
    equations = pd.DataFrame([dict(model=k,term=t,coefficient=c) for k,w in coef.items()
                  for t,c in zip(design.get(k,design["ridge"])[1],w)])
    a = np.vstack(rows)
    x,y,w = a[:,:-2],a[:,-2],a[:,-1]
    forest, boosting = [], []
    residual = y.copy()
    for _ in range(cfg.trees):
        ids = rng.choice(len(x),len(x),p=w/w.sum())
        forest.append(grow(x[ids],y[ids],np.ones(len(x)),4,rng))
        tree = grow(x,residual,w,2)
        boosting.append(tree)
        residual -= .1*predict_tree(tree,x)
    return (coef,forest,boosting), equations


def predict(models, z, context):
    coef,forest,boosting = models
    design = bases(z,context)
    scores = {k:design.get(k,design["ridge"])[0]@w for k,w in coef.items()}
    x = z[:,[TERMS.index(k) for k in SHORT]]
    scores["forest"] = sum(predict_tree(t,x) for t in forest)/len(forest)+np.zeros(len(x))
    scores["boosting"] = .1*sum(predict_tree(t,x) for t in boosting)+np.zeros(len(x))
    return scores


def budgets(p, cfg, full_only):
    """Every method sees the same candidate draws. A full cohort appears exactly once."""
    n = len(p.g)
    yield "all",np.arange(n)
    if full_only:
        return
    rng = np.random.default_rng(cfg.seed+int(hashlib.sha256(p.key["problem_id"].encode()).hexdigest()[:8],16))
    for k in cfg.budgets:
        if k <= n:
            for _ in range(cfg.draws if k<n else 1):
                yield str(k),rng.choice(n,k,replace=False)


def performance(p, models, cfg, final):
    raw = p.x
    draws = list(budgets(p,cfg,cfg.last_stage<10))
    start = perf_counter()
    z = np.vstack([ranks(raw[ix]) for _,ix in draws])
    qubits = p.g.n_physical.to_numpy()
    longest = p.g.longest.to_numpy()
    mm = p.g.method.eq("minorminer").to_numpy()
    idx = np.concatenate([ix for _,ix in draws])
    compact = -qubits[idx].astype(float)*(longest.max()+1)-longest[idx]
    scores = dict(uniform=np.zeros(len(z)),compact=compact,shortest=-longest[idx],
                  minorminer=np.where(mm[idx],compact,-np.inf),
                  contact_pair=(z[:,TERMS.index("single_link_share")]+z[:,TERMS.index("contact_contrast")])/2)
    scores.update({k:z[:,TERMS.index(k)] for k in ("single_link_share","contact_contrast","cut_mw",
                                                  "contrast_load","heavy_single_share")})
    if cfg.final_model in TERMS:
        scores[cfg.final_model] = z[:,TERMS.index(cfg.final_model)]
    scores.update(predict(models,z,moderators(p)))
    if final:
        scores = {k:v for k,v in scores.items() if k in BENCHMARKS or k==cfg.final_model}
    seconds = perf_counter()-start
    names = list(scores)
    all_scores = np.column_stack(list(scores.values()))
    optimum = p.g.optimum_eur_h.iat[0]
    target = p.target("economic_win")-.5
    fits, choices = [], []
    first = 0
    for label,ix in draws:
        n = len(ix)
        s = all_scores[first:first+n]
        first += n
        ok = np.isfinite(s).any(axis=0)
        # Minorminer is unavailable on draws with no such proposal.
        use = np.array(names)[ok]
        w = top(s[:,ok])
        if label=="all":
            predictions = pd.DataFrame(s,columns=names).replace(-np.inf,np.nan)
            predictions.insert(0,"embedding_id",p.g.embedding_id.to_numpy())
            predictions = predictions.assign(**p.key,economic_win=target+.5)
            finite = np.where(np.isfinite(s[:,ok]),s[:,ok],0.)
            centered = finite-finite.mean(axis=0)
            for j,method in enumerate(use):
                # Minorminer is a restricted candidate set, not a scoring function on all rows.
                if method=="minorminer":
                    continue
                diff = target-centered[:,j]
                fits.append(dict(**p.key,model=method,rho=float(rho(ranks(centered[:,j]),ranks(target))),
                                 mse=(diff@diff/n if method in LEARNED and method!="pairwise" else np.nan),
                                 null_mse=target@target/n))
        if cfg.last_stage<10:
            continue
        comparisons = effects(p.cost[ix],w,optimum)
        ref = w[:,list(use).index("compact")]
        against = effects(p.cost[ix],w,optimum,ref)
        costs = p.cost[ix]
        feasible = np.isfinite(costs)
        near = costs <= optimum+.01*abs(optimum)+1e-8
        choices.append(pd.DataFrame(dict(**p.key,budget=label,candidates=n,model=use,**comparisons,
                     compact_lift_pp=against["win_pp"],compact_savings_eur_h=against["savings_eur_h"],
                     compact_joint_pct=against["joint_pct"],compact_near_pp=against["near_pp"],
                     feasible_pct=100*w.T@feasible.mean(axis=1),near_pct=100*w.T@near.mean(axis=1),
                     qubits=w.T@qubits[ix],longest=w.T@longest[ix],
                     regret_pp=100*(economic_win(costs).mean(axis=1).max()-.5)-comparisons["win_pp"])))
    times = dict(**p.key,features_ms_per_mapping=1000*p.g.score_seconds.mean(),
                 all_models_ms_per_mapping=1000*seconds/len(z))
    return fits, predictions, choices, times


def objectives(panel, test, cfg, report):
    final = bool(cfg.final_model)
    report.stage(9,"Frozen holdout evaluation" if final else "Objective models on unseen families")
    natural = [p for p in panel if p.scope=="random"]
    if not natural or not test or (not final and len({p.key["family"] for p in natural})<2):
        report.note("Insufficient eligible training or evaluation families for model comparison.")
        return
    equations, predictions, fits, choices, timing = [], [], [], [], []
    folds = {"holdout":test} if final else {}
    if not final:
        for p in test:
            folds.setdefault(p.key["family"],[]).append(p)
    for fold, validation in folds.items():
        training = [p for p in natural if final or p.key["family"]!=fold]
        models, coefs = train(training,cfg)
        equations.append(coefs.assign(excluded=fold))
        for p in validation:
            results, scores, rows, elapsed = performance(p,models,cfg,final)
            fits.extend(results)
            predictions.append(scores)
            choices.extend(rows)
            timing.append(elapsed)
    if not final:
        _, coefs = train(natural,cfg)
        equations.append(coefs.assign(excluded="none"))
    coef = pd.concat(equations)
    if final:
        coef = coef[coef.model.eq(cfg.final_model)]
    report.save("linear_coefficients",coef)
    report.save("scores",pd.concat(predictions))
    report.save("timings",pd.DataFrame(timing))
    frame = report.save("prediction_by_problem",pd.DataFrame(fits))
    table = []
    for (scope,model),g in frame.groupby(["scope","model"]):
        grids = g.groupby(["network","family"])[["mse","null_mse","rho"]].mean().reset_index()
        boot = resample_grid(grids,cfg)
        r2 = 100*(1-ratio(boot@grids.mse.to_numpy(),boot@grids.null_mse.to_numpy()))
        est = estimate(r2,"r2_pct") if grids.family.nunique()>1 else dict(r2_pct=r2[0])
        table.append(dict(scope=scope,model=model,grids=len(grids),rho=grids.rho.mean(),**est))
    results = pd.DataFrame(table).sort_values(["scope","rho"],ascending=[True,False])
    report.save("prediction",results,["scope","model","grids","rho","r2_pct"],20)
    report.note("Training uses only random development pools. Ranks are centered within a candidate "
                "set. R² applies to calibrated economic win predictions only. Pairwise logistic "
                "ranking uses up to 512 seed-matched pairs per problem. Additive fits use hinge "
                "functions. Forest and boosting use shallow rank-threshold trees on a fixed shortlist. "
                "The coefficient table uses the directions in predictors.csv. Timings separate "
                "generator feature construction from joint scoring of all methods, excluding training.")
    if not choices:
        return
    report.stage(10,"Equal-budget selection")
    detail = pd.concat(choices,ignore_index=True)
    keys = ["scope","budget","model"]
    problem = keys+["network","family","problem_id"]
    means = detail.groupby(problem).mean(numeric_only=True)
    means["draws_used"] = detail.groupby(problem).size()
    report.save("selection_by_problem",means.reset_index())
    metrics = ["win_pp",*[k for k in means if k!="win_pp"]]
    stats = aggregate(means.reset_index(),keys,metrics,cfg,tests=True)
    stats = stats.sort_values(["scope","budget","win_pp"],ascending=[True,True,False])
    report.save("selection",stats)
    full = stats[stats.budget.eq("all")]
    report.save("whole_pool",full,["scope","model","grids","win_pp","win_pp_lo","win_pp_hi",
                "compact_lift_pp","feasible_pp","near_pp","savings_eur_h","qubits"],40)
    bars(report,"full_pool",full[full.scope.eq("random")],"model","win_pp",
         "Economic win gain vs uniform choice (percentage points)")
    report.note("Fixed budgets sample without replacement and recompute ranks. All uses the whole "
                "eligible pool, whose size varies. Random is primary. Selected includes targeted "
                "pairs. Compact minimizes qubits then longest chain. Minorminer restricts compact "
                "to available Minorminer proposals, so check draws_used. Contact pair averages "
                "single-link and contact-contrast ranks. Compact lift subtracts compact's win gain. "
                "Regret compares with the noisy in-sample winner. Savings are conditional on joint "
                "feasibility. Family bootstrap intervals condition on the fitted rules. Budget "
                "curves and comparisons across methods are exploratory.")


def run(root, output, cfg):
    if not 0 <= cfg.last_stage <= 10 or cfg.min_candidates < 2 or cfg.penalty <= 0:
        raise ValueError("Check stage, minimum pool size and regularization.")
    if min(cfg.bootstraps,cfg.splits,cfg.permutations,cfg.draws,cfg.trees,*cfg.budgets) < 1:
        raise ValueError("Use positive simulation counts and budgets.")
    if cfg.final_model is not None and cfg.final_model not in LEARNED+BENCHMARKS+TERMS:
        raise ValueError("Choose a development model name or one term from predictors.csv.")
    report = Report(Path(output)/"final" if cfg.final_model else Path(output))
    (report.root/"options.json").write_text(json.dumps(vars(cfg),indent=2),encoding="utf8")
    source = load(Path(root),cfg,report)
    if source is None or cfg.last_stage==0:
        report.finish()
        return
    data,cycles,cost,matched,info = source
    panel = pools(data,cycles,cost,cfg)
    if not panel:
        report.note(f"No baseline development pool has {cfg.min_candidates} eligible mappings.")
        report.finish()
        return
    report.note("All primary comparisons hold the problem, read budget, sampling seeds and "
                "baseline programming fixed. Positive changes favor the selector. pp denotes "
                "percentage points. The economic reference uses each problem's discrete MW grid.")
    if cfg.final_model:
        report.note(f"Frozen selector {cfg.final_model}. Only the reserved families are evaluated.")
        objectives(panel,pools(data,cycles,cost,cfg,"holdout"),cfg,report)
    else:
        detail = reliability(panel,cfg,report)
        if cfg.last_stage>=2:
            variance(panel,detail,report)
        if cfg.last_stage>=3:
            screen(panel,cfg,report)
        if cfg.last_stage>=4:
            concepts(panel,cycles,cfg,report)
        if cfg.last_stage>=5:
            contributions(panel,cfg,report)
        for stage in (6,7):
            if cfg.last_stage>=stage:
                extensions(panel,cfg,report,stage==7)
        if cfg.last_stage>=8:
            controls(data,cycles,cost,matched,info,cfg,report)
        if cfg.last_stage>=9:
            objectives(panel,panel,cfg,report)
    report.finish()


if __name__ == "__main__":
    dataset = HERE / "out" / "embedding_dataset"
    output = HERE / "out" / "analysis"
    settings = Options(
        last_stage=3,       # 3 = discovery, 8 = mechanisms, 10 = selector benchmarks
        final_model=None,   # Only after choosing a rule on development data, e.g. "ridge" with stage 10
        min_candidates=6, seed=271828,
        splits=64, permutations=199, bootstraps=1000,
        penalty=.05, budgets=(5,10,25,50,100), draws=10, trees=32,
    )
    run(dataset,output,settings)
