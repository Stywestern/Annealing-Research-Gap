"""Stage 2. Replay saved candidates with the emulator and store sparse read counts.

Edit the settings at the bottom. Set plan_only to preview the workload.
"""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "solvers.range_embedding"

import dimod
import numpy as np

from solvers.simulated_quantum_annealing import (
    EmbeddedProblem, EmulatedQPU, Hardware, IsingArrays, SAFreezeout, Schedule,
)
from .demonstration_v1 import (
    database, encode, experiments, get, profile_name, programmed_id, programming, progress, save, unpack,
)
from .r5_evaluation import Spectrum, sample_pair


def select(db, cfg, settings):
    """Freeze a selection using structural and programming data only.

    Keep independent random observations separate from targeted comparisons.
    For each topology also take the Ocean control, a common split at every
    strength, a matched set of shuffles, and extremes of four metrics.
    """
    selected = defaultdict(list)
    rng = np.random.default_rng(cfg["seed"])
    strength = {}
    for raw, key in db.execute("SELECT recipe,id FROM recipe"):
        strength[key] = json.loads(raw)["multiplier"]
    for name, in db.execute("SELECT name FROM topology ORDER BY name"):
        rows = db.execute("""SELECT c.id,c.stats,p.stats FROM candidate c JOIN program p
                             ON c.id=p.id WHERE c.topology=? AND p.bits=? ORDER BY c.id""",
                          (name, settings["selection_bits"]))
        scores = {}
        for key, raw, programmed in rows:
            info, loss = json.loads(raw), json.loads(programmed)["landscape"]
            scores[key] = [info["range"]["scale_factor"], info["cuts"]["max_cut_ratio"],
                           loss["relative_error"], loss["shape_loss"]]
        keys = list(scores)
        if not keys:
            raise ValueError("selection_bits must be present in the stage 1 DAC grid")
        # Equal random budgets in every UTC stratum prevent a weak-chain
        # regime from dominating comparisons on small samples.
        for f in cfg["multipliers"]:
            group = [k for k in keys if strength[k] == f]
            size = min(len(group), settings["per_strength"])
            for key in rng.choice(group, size, replace=False):
                selected[str(key)].append("random")
        if settings["exhaustive"]:
            for key in keys:
                selected[key].append("all")
        for col, label in enumerate(("scale", "cut", "relative", "shape")):
            for choose in (min, max):
                key = choose(keys, key=lambda k: scores[k][col])
                selected[key].append(f"{choose.__name__}_{label}")

    first, shuffle = map(int, np.random.SeedSequence([cfg["seed"], 0]).generate_state(2))
    for recipe, key in db.execute("SELECT recipe,id FROM recipe"):
        r = json.loads(recipe)
        if r["fields"] == "ocean":
            selected[key].append("ocean")
        elif r["split"] == first and r["placement"] == "base":
            if r["multiplier"] == 1. or r["fields"] == r["couplers"]:
                selected[key].append("allocation" if r["multiplier"] == 1. else "strength")
        elif (r["split"] == first and r["shuffle"] == shuffle and r["multiplier"] == 1.
              and r["fields"] == r["couplers"]):
            selected[key].append("placement")
    return {k: sorted(set(v)) for k, v in selected.items()}


def quality(hist, ref, data):
    """Decode empirical reads from the original state table. Empty groups are undefined."""
    if not hist:
        return None
    codes = np.array(list(hist), dtype=int)
    counts = np.array(list(hist.values()), dtype=int)
    cost, error = data["cost"][codes], data["error"][codes]
    feasible = data["feasible"][codes]
    optimum = data["cost"][data["feasible"]].min()
    excess = ref.energy[codes] - ref.minimum

    def pct(mask):
        return float(100 * counts[mask].sum() / counts.sum())

    result = dict(feasible_pct=pct(feasible), mean_imbalance=np.average(error, weights=counts),
                  top5_pct=pct(ref.energy[codes] <= ref.cutoff(.05)),
                  median_excess=np.median(np.repeat(excess, counts)),
                  p90_excess=np.percentile(np.repeat(excess, counts), 90),
                  best_cost=cost[feasible].min() if feasible.any() else None,
                  mean_cost=np.average(cost[feasible], weights=counts[feasible]) if feasible.any() else None)
    # Condition regret on feasible reads. Keep the count for pooling across seeds.
    result["feasible_reads"] = int(counts[feasible].sum())
    spread = np.ptp(data["cost"][data["feasible"]])
    result["cost_regret_pct"] = (100 * (result["mean_cost"] - optimum) / spread
                                 if feasible.any() and spread > 0 else None)
    if "rival" in data:
        result.update(target_pct=pct(codes == data["target"]), rival_pct=pct(codes == data["rival"]))
        result["feasible_g1_mw"] = (np.average(data["mw"][codes[feasible], 0], weights=counts[feasible])
                                    if feasible.any() else None)
    for tol in (1, 2, 5, 10):
        result[f"good{tol}_pct"] = pct(feasible & (cost <= optimum * (1 + tol / 100) + ref.atol))
    return result


def reference_run(sampler, ref, data, seed, reads):
    """S0 common reference. Normalize the unembedded problem by its largest |J|."""
    logical = ref.logical.copy()
    scale = 1. / max(abs(v) for v in logical.quadratic.values())
    logical.scale(scale)
    ar = IsingArrays.from_bqm(logical)
    spins = sampler.sample(ar, num_reads=reads, seed=seed)
    samples = dimod.SampleSet.from_samples((spins, ar.labels), dimod.SPIN, energy=ar.energies(spins))
    hist = ref.histogram(samples)
    return dict(scale=scale, counts=hist, **ref.score(samples), **quality(hist, ref, data))


def paired_result(problem, device, ref, data, setup, bits, seed):
    result = sample_pair(problem, device, ref, seed=seed, keep_counts=True,
                         num_reads=setup["reads"], reads_per_programming=setup["per_cycle"])
    for group, hist in result["counts"].items():
        if hist:
            result[group].update(quality(hist, ref, data))
    result["stages"] = ["S1", "S4"] if not bits else ["S2", "S5"]
    for name in ("physical", "intact"):
        scores = result[name]
        assert scores["reads"] == setup["reads"]
        regret = scores["cost_regret_pct"]
        if scores["feasible_reads"]:
            assert -1e-8 <= regret <= 100 + 1e-8
        else:
            assert regret is None
    assert sum(sum(result["counts"][g].values()) for g in ("broken_reads", "unbroken_reads")) == setup["reads"]
    return result


def sample_temperatures(db, controls, ref, data, hw, cfg, setup):
    """Replay the control recipes with identical programming and seeds at other temperatures."""
    finished = set(db.execute("SELECT id,bits,temperature,seed FROM thermal"))
    total = len(controls) * len(setup["thermal_bits"]) * len(setup["temperatures"]) * len(setup["seeds"])
    for temperature in setup["temperatures"]:
        cold = replace(hw, temperature_mk=temperature)
        sampler = SAFreezeout(cold, Schedule.from_csv(), freeze_s=cfg["freeze_s"], num_sweeps=setup["sweeps"])
        devices = {b: EmulatedQPU(cold, programming(cold, b), sampler) for b in setup["thermal_bits"]}
        for key in sorted(controls):
            tasks = [(key, b, temperature, seed) for b in devices for seed in setup["seeds"]
                     if (key, b, temperature, seed) not in finished]
            if not tasks:
                continue
            packed, mapping = db.execute("""SELECT c.bqm,t.embedding FROM candidate c JOIN topology t
                                            ON c.topology=t.name WHERE c.id=?""", (key,)).fetchone()
            chains = {int(v): q for v, q in json.loads(mapping).items()}
            problem = EmbeddedProblem.from_physical(ref.logical, unpack(packed), chains, cold)
            for bits in {task[1] for task in tasks}:
                raw, = db.execute("SELECT stats FROM program WHERE id=? AND bits=?", (key, bits)).fetchone()
                cycle = devices[bits].program(problem, seed=cfg["seed"])
                if programmed_id(cycle.noisy) != json.loads(raw)["physical_id"]:
                    raise ValueError("Temperature control changed the physical Hamiltonian")
            for task in tasks:
                _, bits, _, seed = task
                result = paired_result(problem, devices[bits], ref, data, setup, bits, seed)
                result["beta"] = sampler.beta_final()
                db.execute("INSERT INTO thermal VALUES (?,?,?,?,?)", (*task, encode(result)))
                finished.add(task)
            db.commit()
            progress(f"Temperature controls {len(finished):,}/{total:,} pairs")
    assert len(finished) == total


def sample_placements(db, devices, ref, data, hw, setup, total):
    """The enforced-intact Hamiltonian is constant in a panel. Sample only the physical model."""
    finished = set(db.execute("SELECT cohort,id,seed FROM placement_sample"))
    rows = db.execute("""SELECT p.cohort,p.id,p.bqm,p.stats,t.embedding FROM placement p
                         JOIN topology t ON p.topology=t.name ORDER BY p.cohort,p.id""")
    for cohort, key, packed, raw, mapping in rows:
        seeds = [s for s in setup["seeds"] if (cohort, key, s) not in finished]
        if not seeds:
            continue
        stats = json.loads(raw)
        device = devices[stats["bits"], 0.]
        chains = {int(v): q for v, q in json.loads(mapping).items()}
        problem = EmbeddedProblem.from_physical(ref.logical, unpack(packed), chains, hw)
        for seed in seeds:
            run = device.sample(problem, seed=seed, num_reads=setup["reads"],
                                reads_per_programming=setup["per_cycle"], keep_programs=True,
                                output_vartype=dimod.SPIN, chain_break_method="majority",
                                postprocess="raw", include_provenance=False)
            for cycle in run.programs:
                if cycle.factor != stats["scale"] or programmed_id(cycle.noisy) != key:
                    raise ValueError(f"Realized program differs from stage 1 in {cohort}")
            breaks = run.chain_breaks["raw"]
            hist = ref.histogram(run.raw_sampleset)
            assert sum(hist.values()) == setup["reads"]
            result = dict(counts=hist, intact_reads_pct=100. - breaks["reads_with_a_break_pct"],
                          mean_break_fraction=breaks["mean"],
                          per_chain=dict(zip(problem.variables, breaks["per_chain"], strict=True)),
                          **ref.score(run.raw_sampleset), **quality(hist, ref, data))
            task = (cohort, key, seed)
            db.execute("INSERT INTO placement_sample VALUES (?,?,?,?)", (*task, encode(result)))
            finished.add(task)
            if len(finished) % max(1, total // 100) == 0:
                progress(f"Placement sampling {len(finished):,}/{total:,} ({len(finished) / total:.0%})")
        db.commit()
    if len(finished) != total:
        raise ValueError("Incomplete placement panel")


def run(db, profile, setup, *, plan_only=False):
    if not get(db, "complete"):
        raise ValueError("Finish stage 1 first")
    cfg = get(db, "config")
    if profile_name(profile) != cfg["profile"]:
        raise ValueError("Profile differs from stage 1")
    selected = select(db, cfg, setup)
    if not set(setup["widths"]).issubset(cfg["bits"]):
        raise ValueError("All sampled widths must exist in stage 1")
    if not setup["seeds"] or len(set(setup["seeds"])) != len(setup["seeds"]):
        raise ValueError("Specify distinct sampling seeds")
    if not set(cfg.get("panel_bits", [])) <= set(setup["widths"]):
        raise ValueError("Include all placement panel widths in stage 2")
    conditions = [(b, 0.) for b in setup["widths"]]  # Legacy sigma column remains zero.
    total = len(selected) * len(conditions) * len(setup["seeds"])
    panels = db.execute("SELECT count(*) FROM placement").fetchone()[0] if cfg.get("panel_bits") else 0
    panel_runs = panels * len(setup["seeds"])
    controls = {r["id"] for r in get(db, "controls") or []}
    temperatures = setup["temperatures"]
    nominal = get(db, "temperature_mk")
    if temperatures and (not controls or not controls.issubset(selected)):
        raise ValueError("Run the sensitivity version of stage 1 first")
    if (len(set(temperatures)) != len(temperatures) or nominal in temperatures
            or any(t <= 0 or not np.isfinite(t) for t in temperatures)):
        raise ValueError("Supply distinct positive extra temperatures, excluding the hardware default")
    thermal_bits = setup["thermal_bits"]
    if len(set(thermal_bits)) != len(thermal_bits) or not set(thermal_bits) <= set(setup["widths"]):
        raise ValueError("Temperature controls require distinct sampled widths")
    extra = len(controls) * len(thermal_bits) * len(temperatures) * len(setup["seeds"])
    if plan_only:
        print(f"{total:,} nominal pairs, {extra:,} temperature pairs, {panel_runs:,} placement runs, "
              f"{(total + extra + panel_runs) * setup['reads']:,} physical reads")
        return

    old = get(db, "sampling")
    if old and {**old, "exhaustive": setup["exhaustive"]} != setup:
        raise ValueError("Sampling settings changed. Use a separate experiment directory.")
    if old and old["exhaustive"] and not setup["exhaustive"]:
        raise ValueError("Set exhaustive = True to resume this experiment")
    save(db, "sampling", setup)
    save(db, "selection", selected)
    db.commit()

    data = {k: np.asarray(v) for k, v in get(db, "dispatch").items()}
    ref = Spectrum(unpack(get(db, "logical"), data["labels"].tolist()), atol=1e-7)
    if ref.labels != list(data["labels"]):
        raise ValueError("Stored state codes and logical variable order disagree")
    hw = Hardware.ideal_zephyr(m=cfg["zephyr_m"])
    sampler = SAFreezeout(hw, Schedule.from_csv(), freeze_s=cfg["freeze_s"], num_sweeps=setup["sweeps"])
    if not np.isclose(sampler.beta_final(), get(db, "beta")):
        raise ValueError("Schedule or temperature differs from stage 1")
    for seed in setup["seeds"]:
        if not get(db, f"S0_{seed}"):
            save(db, f"S0_{seed}", reference_run(sampler, ref, data, seed, setup["reads"]))
            db.commit()

    devices = {(b, s): EmulatedQPU(hw, programming(hw, b), sampler) for b, s in conditions}
    finished = set(db.execute("SELECT id,bits,sigma,seed FROM sample"))
    for key in sorted(selected):
        tasks = [(key, b, s, seed) for b, s in conditions for seed in setup["seeds"]
                 if (key, b, s, seed) not in finished]
        if not tasks:
            continue
        packed, mapping = db.execute("""SELECT c.bqm,t.embedding FROM candidate c JOIN topology t
                                        ON c.topology=t.name WHERE c.id=?""", (key,)).fetchone()
        chains = {int(v): q for v, q in json.loads(mapping).items()}
        problem = EmbeddedProblem.from_physical(ref.logical, unpack(packed), chains, hw)
        for task in tasks:
            _, bits, sigma, seed = task
            result = paired_result(problem, devices[bits, sigma], ref, data, setup, bits, seed)
            db.execute("INSERT INTO sample VALUES (?,?,?,?,?)", (*task, encode(result)))
            db.commit()
            finished.add(task)
            if len(finished) % max(1, total // 100) == 0:
                progress(f"Sampling {len(finished):,}/{total:,} pairs ({len(finished) / total:.0%})")
    if extra:
        sample_temperatures(db, controls, ref, data, hw, cfg, setup)
    if panels:
        sample_placements(db, devices, ref, data, hw, setup, panel_runs)
    print(f"\rStage 2 complete. {len(finished) + extra:,} pairs, {panel_runs:,} placement runs.".ljust(65))


if __name__ == "__main__":
    profile = "quick"
    output_dir = None
    plan_only = False
    exhaustive = False
    selection_bits = 8     # Used only for choosing targeted controls
    cases = None           # Or ["d375_switch_low", "d375_switch_high"]
    temperatures = [10., 5.]  # Extra mK sensitivity checks alongside the hardware default
    thermal_bits = [0, 8, 12]  # Ocean, level and random base allocations at 1× UTC

    if profile_name(profile) == "quick":
        reads, sweeps, reads_per_programming = 100, 100, 50
        seeds = list(range(101, 106))
        per_strength = 8   # Random candidates per multiplier and topology
        widths = [0, 5, 8, 12]
    else:
        reads, sweeps, reads_per_programming = 1000, 1000, 100
        seeds = list(range(101, 111))
        per_strength = 12
        widths = [0, 5, 8, 12, 16]

    setup = dict(version=4, temperatures=temperatures, thermal_bits=thermal_bits,
                 reads=reads, sweeps=sweeps, per_cycle=reads_per_programming,
                 seeds=seeds, per_strength=per_strength, exhaustive=exhaustive,
                 selection_bits=selection_bits, widths=widths)
    folders = experiments(profile, output_dir)
    if cases is not None and set(cases) - {p.name for p in folders}:
        raise ValueError("Unknown case. Check cases.json")
    for folder in folders:
        if cases is None or folder.name in cases:
            print(f"Stage 2  |  {folder.name}", flush=True)
            with database(profile, folder) as db:
                run(db, profile, setup, plan_only=plan_only)
