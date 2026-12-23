"""Stage 2. Replay saved candidates with the emulator and store sparse read counts.

Edit the settings at the bottom. Set plan_only to preview the workload.
Stop and relaunch with a different parallel setting to resume the same experiment.
"""

import json
import os
import signal
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

if __name__ in ("__main__", "__mp_main__") and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "solvers.range_embedding.experiments"

if __name__ == "__mp_main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Let the parent drain batches on Ctrl+C.
    # Limit nested numerical threads before importing NumPy.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

import dimod
import numpy as np

from solvers.simulated_quantum_annealing import (
    EmbeddedProblem, EmulatedQPU, Hardware, IsingArrays, SAFreezeout, Schedule,
)
from solvers.simulated_quantum_annealing.s4_postprocess import broken_chains, chain_indices, resolve_chains
from .generate_embedding_candidates import (
    CD_ROOT, CD_STUDY, CD_WIDTHS, STUDY, STUDY_WIDTHS, cd_sampling, database, encode, experiments, get,
    profile_name, programmed_id, programming, progress, save, study_cases, unpack,
)
from ..r5_evaluation import Spectrum, intact_reads, sample_pair


def select(db, cfg, settings):
    """Freeze a selection using structural and programming data only.

    Keep independent random observations separate from targeted comparisons.
    For each topology also take the Ocean control, a common split at every
    strength, a matched set of shuffles, and extremes of four metrics.
    """
    selected = defaultdict(list)
    rng = np.random.default_rng(cfg["seed"])
    strength, canonical = {}, {}
    for raw, key in db.execute("SELECT recipe,id FROM recipe"):
        strength[key] = json.loads(raw)["multiplier"]
        canonical[key] = min(raw, canonical.get(key, raw))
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
        # Keep a separate random sample at each strength. In long runs, use a
        # stable recipe order because the same allocation changes ID with price.
        for f in cfg["multipliers"]:
            group = [k for k in keys if strength[k] == f]
            budget = settings["per_strength"]
            if "reference_candidates" in settings:
                group.sort(key=canonical.__getitem__)
                rng = np.random.default_rng([cfg["seed"], *name.encode(), round(100 * f)])
                if f == 1.:
                    budget = settings["reference_candidates"]
            size = min(len(group), budget)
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
    # Retain both counts so conditional rates can be pooled even for rare hits.
    result["feasible_reads"] = int(counts[feasible].sum())
    result["ground_reads"] = int(counts[ref.ground[codes]].sum())
    assert result["ground_reads"] <= result["feasible_reads"]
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


@dataclass(frozen=True)
class Batch:
    """One physical model and DAC setting, with only the missing seeds."""
    key: str
    packed: str
    mapping: str
    bits: int
    seeds: tuple
    temperature: float | None = None
    expected_id: str | None = None
    cohort: str | None = None
    scale: float | None = None
    mode: str = "main"


def candidate_batches(db, keys, widths, seeds, finished, temperatures=(None,)):
    """Only the parent queries SQLite. The nominal condition keeps its legacy sigma of zero."""
    for temperature in temperatures:
        condition = 0. if temperature is None else temperature
        for key in keys:
            model = None
            for bits in widths:
                pending = tuple(s for s in seeds if (key, bits, condition, s) not in finished)
                if not pending:
                    continue
                if model is None:
                    model = db.execute("""SELECT c.bqm,t.embedding FROM candidate c JOIN topology t
                                          ON c.topology=t.name WHERE c.id=?""", (key,)).fetchone()
                expected = None
                if temperature is not None:
                    raw, = db.execute("SELECT stats FROM program WHERE id=? AND bits=?", (key, bits)).fetchone()
                    expected = json.loads(raw)["physical_id"]
                yield Batch(key, *model, bits, pending, temperature, expected)


def placement_batches(db, seeds, finished):
    rows = db.execute("""SELECT p.cohort,p.id,p.bqm,p.stats,t.embedding FROM placement p
                         JOIN topology t ON p.topology=t.name ORDER BY p.cohort,p.id""")
    for cohort, key, packed, raw, mapping in rows:
        pending = tuple(s for s in seeds if (cohort, key, s) not in finished)
        if pending:
            stats = json.loads(raw)
            yield Batch(key, packed, mapping, stats["bits"], pending, cohort=cohort, scale=stats["scale"])


def placement_result(problem, device, ref, data, setup, batch, seed):
    """Only the physical model varies within a placement panel."""
    run = device.sample(problem, seed=seed, num_reads=setup["reads"],
                        reads_per_programming=setup["per_cycle"], keep_programs=True,
                        output_vartype=dimod.SPIN, chain_break_method="majority",
                        postprocess="raw", include_provenance=False)
    for cycle in run.programs:
        if cycle.factor != batch.scale or programmed_id(cycle.noisy) != batch.key:
            raise ValueError(f"Realized program differs from stage 1 in {batch.cohort}")
    breaks = run.chain_breaks["raw"]
    hist = ref.histogram(run.raw_sampleset)
    assert sum(hist.values()) == setup["reads"]
    return dict(counts=hist, intact_reads_pct=100. - breaks["reads_with_a_break_pct"],
                mean_break_fraction=breaks["mean"],
                per_chain=dict(zip(problem.variables, breaks["per_chain"], strict=True)),
                **ref.score(run.raw_sampleset), **quality(hist, ref, data))


class Replay:
    """Build the reference and emulator once per process for this dispatch case."""

    def __init__(self, cfg, setup, logical, dispatch, beta):
        self.cfg, self.setup = cfg, setup
        self.data = {k: np.asarray(v) for k, v in dispatch.items()}
        self.ref = Spectrum(unpack(logical, dispatch["labels"]), atol=1e-7)
        if self.ref.labels != dispatch["labels"]:
            raise ValueError("Stored state codes and logical variable order disagree")
        hw = Hardware.ideal_zephyr(m=cfg["zephyr_m"])
        schedule = Schedule.from_csv()
        self.devices = {}
        for temperature in (None, *setup["temperatures"]):
            hardware = hw if temperature is None else replace(hw, temperature_mk=temperature)
            sampler = SAFreezeout(hardware, schedule, freeze_s=cfg["freeze_s"], num_sweeps=setup["sweeps"])
            if temperature is None:
                if not np.isclose(sampler.beta_final(), beta):
                    raise ValueError("Schedule or temperature differs from stage 1")
                self.nominal = sampler
            widths = setup["widths"] if temperature is None else setup["thermal_bits"]
            for bits in widths:
                self.devices[temperature, bits] = EmulatedQPU(hardware, programming(hardware, bits), sampler)

    def sample(self, batch):
        device = self.devices[batch.temperature, batch.bits]
        chains = {int(v): q for v, q in json.loads(batch.mapping).items()}
        problem = EmbeddedProblem.from_physical(self.ref.logical, unpack(batch.packed), chains, device.hw)
        if batch.temperature is not None:
            cycle = device.program(problem, seed=self.cfg["seed"])
            if programmed_id(cycle.noisy) != batch.expected_id:
                raise ValueError("Temperature control changed the physical Hamiltonian")

        rows = []
        for seed in batch.seeds:
            if batch.cohort is not None:
                result = placement_result(problem, device, self.ref, self.data, self.setup, batch, seed)
                task = (batch.cohort, batch.key, seed)
            else:
                result = paired_result(problem, device, self.ref, self.data, self.setup, batch.bits, seed)
                if batch.temperature is not None:
                    result["beta"] = device.sampler.beta_final()
                task = (batch.key, batch.bits, batch.temperature or 0., seed)
            rows.append((*task, encode(result)))
        return rows


def init_worker(*args):
    global _replay
    cls = StudyReplay if args[0].get("study") in (STUDY, CD_STUDY, "research_a_v1") else Replay
    _replay = cls(*args)


def sample_worker(batch):
    return _replay.sample(batch)


def completed_batches(jobs, replay, pool, workers):
    """Keep the queue bounded and save faster batches as soon as they finish."""
    if pool is None:
        for job in jobs:
            yield job, replay.sample(job)
        return

    pending, jobs = {}, iter(jobs)
    while True:
        while len(pending) < 2 * workers:
            job = next(jobs, None)
            if job is None:
                break
            pending[pool.submit(sample_worker, job)] = job
        if not pending:
            return
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            yield pending.pop(future), future.result()


def run(db, profile, setup, *, plan_only=False, workers=1, verify_parallel=True):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("Choose a positive integer for workers")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = min(workers, available)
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
    total = len(selected) * len(setup["widths"]) * len(setup["seeds"])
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
    mode = f"{workers} workers" if workers > 1 else "serial"
    print(f"{mode}  |  {total:,} nominal pairs, {extra:,} temperature pairs, {panel_runs:,} placement runs, "
          f"{(total + extra + panel_runs) * setup['reads']:,} physical reads", flush=True)
    if plan_only:
        return

    old = get(db, "sampling")
    if old and {**old, "exhaustive": setup["exhaustive"]} != setup:
        raise ValueError("Sampling settings changed. Use a separate experiment directory.")
    if old and old["exhaustive"] and not setup["exhaustive"]:
        raise ValueError("Set exhaustive = True to resume this experiment")
    if old == setup and get(db, "selection") != selected:
        raise ValueError("Candidate selection changed. Use a separate experiment directory.")
    save(db, "sampling", setup)
    save(db, "selection", selected)
    db.commit()

    seeds = setup["seeds"]
    inputs = cfg, setup, get(db, "logical"), get(db, "dispatch"), get(db, "beta")
    replay = Replay(*inputs)
    for seed in seeds:
        if not get(db, f"S0_{seed}"):
            result = reference_run(replay.nominal, replay.ref, replay.data, seed, setup["reads"])
            save(db, f"S0_{seed}", result)
            db.commit()

    # Only the parent owns a database connection. Spawn avoids inheriting it into workers.
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                   initializer=init_worker, initargs=inputs)
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        if stopping:
            raise KeyboardInterrupt
        stopping = True

    def collect(label, jobs, initial, target, insert):
        def remaining():
            for job in jobs:
                if stopping:
                    break
                yield job

        started, count = monotonic(), initial
        check = verify_parallel and pool is not None
        if count < target:
            progress(f"{label} {count:,}/{target:,}")
        for job, rows in completed_batches(remaining(), replay, pool, workers):
            if check:
                # Replay one seed per phase locally. Only the worker's rows enter SQLite.
                local = replay.sample(replace(job, seeds=job.seeds[:1]))[0]
                same_counts = json.loads(local[-1])["counts"] == json.loads(rows[0][-1])["counts"]
                if local[:-1] != rows[0][:-1] or not same_counts:
                    raise ValueError(f"Serial and parallel read counts differ in {label} for {job.key}")
                check = False
            db.executemany(insert, rows)
            db.commit()
            count += len(rows)
            rate = (count - initial) / (monotonic() - started)
            hours = (target - count) / rate / 3600
            status = "finishing queued batches" if stopping else f"{rate:.2f}/s  |  about {hours:.1f} h left"
            progress(f"{label} {count:,}/{target:,}  |  {status}")
        if stopping:
            raise KeyboardInterrupt
        if count != target:
            raise ValueError(f"{label} incomplete or unexpected saved conditions")

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        finished = set(db.execute("SELECT id,bits,sigma,seed FROM sample"))
        ordered = [key for key, in db.execute("SELECT id FROM candidate ORDER BY topology,id") if key in selected]
        jobs = candidate_batches(db, ordered, setup["widths"], seeds, finished)
        collect("Nominal pairs", jobs, len(finished), total, "INSERT INTO sample VALUES (?,?,?,?,?)")

        if extra:
            finished = set(db.execute("SELECT id,bits,temperature,seed FROM thermal"))
            jobs = candidate_batches(db, sorted(controls), thermal_bits, seeds, finished, temperatures)
            collect("Temperature pairs", jobs, len(finished), extra, "INSERT INTO thermal VALUES (?,?,?,?,?)")
        if panels:
            finished = set(db.execute("SELECT cohort,id,seed FROM placement_sample"))
            jobs = placement_batches(db, seeds, finished)
            collect("Placement runs", jobs, len(finished), panel_runs, "INSERT INTO placement_sample VALUES (?,?,?,?)")
    finally:
        signal.signal(signal.SIGINT, previous)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    print(f"\rStage 2 complete. {total + extra:,} pairs, {panel_runs:,} placement runs.".ljust(65))


# Research Question A. These sampler controls are local to the experiment.

class RandomOrderSA(SAFreezeout):
    """Same geometric beta schedule as SAFreezeout with random-site proposals."""

    def _sample_anneal(self, ar, num_reads, seed, hot, cold):
        from dwave.samplers import SimulatedAnnealingSampler

        result = SimulatedAnnealingSampler().sample(
            ar.to_bqm(), num_reads=num_reads, num_sweeps=self.num_sweeps, beta_range=(hot, cold),
            beta_schedule_type="geometric", randomize_order=True, seed=seed)
        cols = [result.variables.index(v) for v in ar.labels]
        return result.record.sample[:, cols].astype(np.int8), {"randomize_order": True}


def extra_moves(ar, start, chains, beta, sweeps, seed, mixed):
    """Fixed-beta Metropolis control from an identical raw endpoint.

    Each sweep has one proposal per physical spin plus one per multi-qubit chain.
    The extra proposal flips a random member or the whole chain. Both are symmetric
    proposals selected independently of the current state. Broken chains are allowed.
    """
    rng = np.random.default_rng([seed, 701])
    spins = start.copy()
    energy = ar.energies(spins)
    groups = [c for c in chains if len(c) > 1]
    accepted = attempts = 0
    for _ in range(sweeps):
        extras = [[int(rng.choice(c))] for c in groups]
        for k in rng.permutation(ar.n_qubits + len(groups)):
            extra = k >= ar.n_qubits
            if extra:
                cols = (groups if mixed else extras)[k - ar.n_qubits]
            else:
                cols = [k]
            trial = spins.copy()
            trial[:, cols] *= -1
            proposed = ar.energies(trial)
            take = rng.random(len(spins)) < np.exp(-beta * np.maximum(proposed - energy, 0.))
            spins[take] = trial[take]
            energy[take] = proposed[take]
            if extra:
                attempts += len(spins)
                accepted += int(take.sum())
    np.testing.assert_allclose(energy, ar.energies(spins), atol=1e-10)
    return spins, 100 * accepted / attempts if attempts else None


def check_moves():
    """A two-spin local minimum is escapable as a pair. Opposing fields can still break it."""
    ar = IsingArrays(labels=[0, 1], h=[.25, .25], rows=[0], cols=[1], J=[-2.])
    start = np.ones((4, 2), dtype=np.int8)
    chains = [np.array([0, 1])]
    for mixed in (False, True):
        end, _ = extra_moves(ar, start, chains, beta=1000., sweeps=1, seed=7, mixed=mixed)
        np.testing.assert_array_equal(end, -start if mixed else start)
        conflict = ar.with_values(h=[3., -3.])
        end, _ = extra_moves(conflict, start, chains, beta=1000., sweeps=1, seed=7, mixed=mixed)
        assert broken_chains(end, chains).all()


def study_quality(samples, ref, data):
    """All percentages refer to reads in this group. Preserve counts for pooling."""
    if not len(samples):
        return dict(reads=0, ground_reads=0, top_reads=0, counts={})
    hist = ref.histogram(samples)
    idx, counts = np.array(list(hist), dtype=int), np.array(list(hist.values()), dtype=int)
    total = int(counts.sum())
    ground = int(counts[ref.ground[idx]].sum())
    top = int(counts[ref.energy[idx] <= ref.cutoff(.01)].sum())
    row = dict(reads=total, ground_reads=ground, top_reads=top, ground_pct=100 * ground / total,
               top_pct=100 * top / total, mean_excess=np.average(ref.energy[idx] - ref.minimum, weights=counts),
               counts=hist)
    if "feasible" in data:
        ok = data["feasible"][idx]
        row.update(feasible_reads=int(counts[ok].sum()), feasible_pct=100 * counts[ok].sum() / total)
        assert ground <= row["feasible_reads"]
        if "reward" in data:
            values = data["reward"][idx]
            row["mean_reward_feasible"] = np.average(values[ok], weights=counts[ok]) if ok.any() else None
            best = data["reward"][data["feasible"]].max()
            good = ok & (values >= .9 * best - ref.atol)
        else:
            best = data["cost"][data["feasible"]].min()
            good = ok & (data["cost"][idx] <= 1.1 * best + ref.atol)
            row["mean_cost_feasible"] = np.average(data["cost"][idx][ok], weights=counts[ok]) if ok.any() else None
        row["good10_pct"] = 100 * counts[good].sum() / total
    return row


def study_pair(problem, device, ref, data, batch, seed, setup):
    audit = batch.mode != "main"
    reads = setup["audit_reads"] if audit else setup["reads"]
    # ICE and spin reversals are disabled. A single program suffices per matched seed.
    run = device.sample(problem, seed=seed, num_reads=reads, reads_per_programming=reads,
                        output_vartype=dimod.SPIN, postprocess="raw", chain_break_method="majority",
                        keep_target=True, keep_programs=True, include_provenance=False)
    program, = run.programs
    cycle, = run.cycles
    if programmed_id(program.noisy) != batch.expected_id:
        raise ValueError("Stage 2 must sample the physical Hamiltonian scored in stage 1")
    raw = run.raw_target_sampleset
    spins = raw.record.sample[:, [raw.variables.index(q) for q in program.ideal.labels]]
    chains = chain_indices(problem)
    broken = broken_chains(spins, chains)
    intact = ~broken.any(axis=1)
    majority = run.raw_sampleset
    assert np.array_equal(majority.record.chain_break_fraction == 0, intact)
    assert list(majority.variables) == list(problem.variables)
    # Only tied votes change. Weighted decoding would also change non-tied longer chains.
    ties = np.column_stack([spins[:, c].sum(axis=1) == 0 for c in chains])
    if setup.get("study") == CD_STUDY:
        scores = study_quality(majority, ref, data)
        if scores["reads"] != reads:
            raise ValueError("Missing majority reads")
        return dict(groups={"majority": scores}, intact_pct=100 * intact.mean(), tie_pct=100 * ties.any(axis=1).mean(),
                    breaks=dict(zip(problem.variables, broken.mean(axis=0))), sampler_seed=cycle.sampler_seed)
    logical = intact_reads(problem, program, device.sampler, num_reads=reads, seed=cycle.sampler_seed, stage="noisy")
    unbiased = majority.record.sample.copy()
    rng = np.random.default_rng([seed, 702])
    unbiased[ties] = rng.choice([-1, 1], size=int(ties.sum()))
    fair = dimod.SampleSet.from_samples_bqm((unbiased, problem.variables), problem.logical, sort_labels=False)

    def subset(mask):
        return dimod.SampleSet(majority.record[mask], majority.variables, {}, dimod.SPIN)

    samples = dict(logical=logical, majority=majority, fair_ties=fair,
                   unbroken=subset(intact), broken=subset(~intact))
    diagnostics = {}
    if batch.mode == "baseline":
        multi = np.array([len(c) > 1 for c in chains])
        for mode in ("single_tail", "mixed_tail"):
            updated, rate = extra_moves(program.noisy, spins, chains, device.sampler.beta_final(),
                                        setup["tail_sweeps"], seed, mode == "mixed_tail")
            breaks = broken_chains(updated, chains)
            samples[mode] = resolve_chains(problem, updated, chains, breaks)
            changed = samples[mode].record.sample != majority.record.sample
            eligible = multi & ~broken & ~breaks
            diagnostics[mode] = dict(extra_accept_pct=rate, final_intact_pct=100 * (~breaks.any(axis=1)).mean(),
                                     changed_pct=100 * changed.any(axis=1).mean(),
                                     reoriented=int((changed & eligible).sum()), intact_endpoints=int(eligible.sum()))
    if batch.mode == "pt":
        diagnostics["majority"] = {"swap_accept_pct": 100 * np.mean(cycle.sampling["pt_swap_acceptance"])}
    groups = {k: study_quality(v, ref, data) for k, v in samples.items()}
    for k, values in diagnostics.items():
        groups[k].update(values)
    assert groups["unbroken"]["reads"] + groups["broken"]["reads"] == reads
    assert groups["unbroken"]["ground_reads"] + groups["broken"]["ground_reads"] == groups["majority"]["ground_reads"]
    assert all(groups[k]["reads"] == reads for k in ("logical", "majority", "fair_ties"))
    if not ties.any():
        assert groups["majority"]["counts"] == groups["fair_ties"]["counts"]
    return dict(groups=groups, intact_pct=100 * intact.mean(), tie_pct=100 * ties.any(axis=1).mean(),
                breaks=dict(zip(problem.variables, broken.mean(axis=0))), sampler_seed=cycle.sampler_seed)


class StudyReplay:
    """Build the common reference and the small set of comparison samplers once per worker."""

    def __init__(self, cfg, setup, logical, data, beta):
        self.setup = setup
        self.ref = Spectrum(unpack(logical, data["labels"]), atol=1e-7)
        self.data = {k: np.asarray(v) for k, v in data.items()}
        hw = Hardware.ideal_zephyr(m=cfg["zephyr_m"])
        schedule = Schedule.from_csv()
        self.devices = {}
        for mode in ["main", *setup["audit_modes"]]:
            sampler_type = RandomOrderSA if mode == "random_order" else SAFreezeout
            sweeps = setup["sweeps"]
            if mode == "longer":
                sweeps *= setup["sweep_multiplier"]
            if mode == "pt":
                sweeps = setup["pt_sweeps"]
            sampler = sampler_type(hw, schedule, freeze_s=cfg["freeze_s"], num_sweeps=sweeps,
                                   method="pt" if mode == "pt" else "anneal", pt_replicas=setup["replicas"])
            if not np.isclose(sampler.beta_final(), beta) or self.ref.labels != data["labels"]:
                raise ValueError("Schedule, temperature or state ordering changed since stage 1")
            widths = setup["widths"] if mode == "main" else [16]
            for bits in widths:
                self.devices[mode, bits] = EmulatedQPU(hw, programming(hw, bits), sampler)

    def sample(self, batch):
        device = self.devices[batch.mode, batch.bits]
        mapping = {int(v): q for v, q in json.loads(batch.mapping).items()}
        problem = EmbeddedProblem.from_physical(self.ref.logical, unpack(batch.packed), mapping, device.hw)
        rows = []
        for seed in batch.seeds:
            result = study_pair(problem, device, self.ref, self.data, batch, seed, self.setup)
            rows.append((batch.key, batch.bits, batch.mode, seed, encode(result)))
        return rows


def study_plan(panel, diagnostic_layout, setup):
    """Replay selectors and the UTC validation cohort once per distinct ID and width."""
    if setup.get("study") == CD_STUDY:
        if not panel or {r["bits"] for r in panel} != set(setup["widths"]):
            raise ValueError("Missing C panel or mismatched widths")
        return {(r["id"], r["bits"], "main"): setup["seeds"] for r in panel}
    main = sorted({r["id"] for r in panel})
    controls = sorted({r["id"] for r in panel
                       if r["selector"] == "ocean" and r["topology"] == diagnostic_layout})
    if not main or not controls:
        raise ValueError("Missing frozen selection or sampler control")
    jobs = {(key, b, "main"): setup["seeds"] for key in main for b in setup["widths"]}
    jobs.update({(key, 16, mode): setup["audit_seeds"] for key in controls for mode in setup["audit_modes"]})
    return jobs


def run_study(db, profile, setup, *, plan_only, workers, verify_parallel):
    cfg = get(db, "config")
    cd = setup.get("study") == CD_STUDY
    if not get(db, "complete") or cfg.get("study") != setup.get("study", STUDY) or cfg["profile"] != profile:
        raise ValueError("Finish the matching stage 1 first")
    for name in (("widths", "seeds") if cd else ("widths", "seeds", "audit_seeds", "audit_modes")):
        if not setup[name] or len(set(setup[name])) != len(setup[name]):
            raise ValueError(f"Use distinct values for {name}")
    if not set(setup["widths"]) <= set(cfg["bits"]) or set(setup["seeds"]) & set(setup["audit_seeds"]):
        raise ValueError("Check stage 1 widths and keep the two seed sets disjoint")
    if not cd and (not set(setup["audit_modes"]) <= {"baseline", "longer", "random_order", "pt"}
                   or "baseline" not in setup["audit_modes"]):
        raise ValueError("Include the baseline sampler and choose supported audit modes")
    if min(workers, setup["reads"], setup["audit_reads"], setup["tail_sweeps"]) < 1:
        raise ValueError("Worker count, reads and tail sweeps must be positive")
    if get(db, "sampling") not in (None, setup):
        raise ValueError("Sampling settings changed. Choose a separate output_dir.")
    workers = min(workers, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    panel = get(db, "panel")
    cohort = {r["id"] for r in panel if r["selector"] == "cohort"}
    plan = study_plan(panel, get(db, "diagnostic_layout"), setup)
    tasks = {(key, b, mode, s) for (key, b, mode), seeds in plan.items() for s in seeds}
    main = sum(mode == "main" for _, _, mode, _ in tasks)
    reads = main * setup["reads"] + (len(tasks) - main) * setup["audit_reads"]
    print(f"{workers} worker(s)  |  {len(cohort)} UTC validation candidates  |  "
          f"{main:,} main pairs, {len(tasks)-main:,} sampler checks, "
          f"{reads:,} physical reads", flush=True)
    if plan_only:
        return
    if not cd:
        check_moves()
    db.execute("""CREATE TABLE IF NOT EXISTS trial (id TEXT, bits INTEGER, mode TEXT, seed INTEGER,
                  stats TEXT, PRIMARY KEY(id,bits,mode,seed))""")
    finished = set(db.execute("SELECT id,bits,mode,seed FROM trial"))
    if not finished <= tasks:
        raise ValueError("Saved tasks differ from the current selection")
    save(db, "sampling", setup)
    save(db, "expected_trials", len(tasks))
    db.commit()
    if finished == tasks:
        print("Stage 2 already complete")
        return

    def batches():
        for (key, bits, mode), seeds in plan.items():
            pending = tuple(s for s in seeds if (key, bits, mode, s) not in finished)
            if pending:
                packed, mapping, stats = db.execute("""SELECT c.bqm,t.embedding,p.stats FROM candidate c
                    JOIN topology t ON t.name=c.topology JOIN program p ON p.id=c.id
                    WHERE c.id=? AND p.bits=?""", (key, bits)).fetchone()
                yield Batch(key, packed, mapping, bits, pending, mode=mode, expected_id=json.loads(stats)["physical_id"])

    inputs = cfg, setup, get(db, "logical"), get(db, "data"), get(db, "beta")
    replay = StudyReplay(*inputs)
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init_worker, initargs=inputs)
    count = len(finished)
    previous = signal.getsignal(signal.SIGINT)
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        if stopping:
            raise KeyboardInterrupt
        stopping = True

    def remaining():
        for batch in batches():
            if stopping:
                break
            yield batch

    signal.signal(signal.SIGINT, request_stop)
    try:
        for job, rows in completed_batches(remaining(), replay, pool, workers):
            if pool is not None and verify_parallel:
                local = replay.sample(replace(job, seeds=job.seeds[:1]))[0]
                def counts(row):
                    return {g: x["counts"] for g, x in json.loads(row[-1])["groups"].items()}

                if local[:-1] != rows[0][:-1] or counts(local) != counts(rows[0]):
                    raise ValueError(f"Serial and parallel results differ for {job.key}")
                verify_parallel = False
            db.executemany("INSERT INTO trial VALUES (?,?,?,?,?)", rows)
            db.commit()
            count += len(rows)
            progress(f"{job.mode}  |  {count:,}/{len(tasks):,} pairs saved")
        if stopping:
            raise KeyboardInterrupt
    finally:
        signal.signal(signal.SIGINT, previous)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    if count != len(tasks):
        raise ValueError("Incomplete stage 2 schedule")
    print(f"\rStage 2 complete. {count:,} pairs.".ljust(64))


def original_experiment(profile, output_dir, parallel, workers, verify_parallel, plan_only, cases):
    exhaustive = False
    selection_bits = 8     # Used only for choosing targeted controls
    temperatures = [10., 5.]  # Extra mK sensitivity checks alongside the hardware default

    if profile_name(profile) == "quick":
        reads, sweeps, reads_per_programming = 100, 100, 50
        seeds = list(range(101, 106))
        per_strength = 8   # Random candidates per multiplier and topology
        widths = [0, 5, 8, 12]
        thermal_bits = [0, 8, 12]
    else:
        reads, sweeps, reads_per_programming = 1000, 1000, 100
        seeds = list(range(201, 211))  # Two fresh blocks, 201–205 and 206–210
        per_strength = 12
        reference_candidates = 32      # Random allocations per layout at 1× UTC
        widths = [0, 5, 8, 12, 16]
        thermal_bits = [0, 8, 12, 16]  # Matched Ocean, level and random controls

    setup = dict(version=4, temperatures=temperatures, thermal_bits=thermal_bits,
                 reads=reads, sweeps=sweeps, per_cycle=reads_per_programming,
                 seeds=seeds, per_strength=per_strength, exhaustive=exhaustive,
                 selection_bits=selection_bits, widths=widths)
    if profile_name(profile) == "main":
        setup.update(version=5, reference_candidates=reference_candidates)
    folders = experiments(profile, output_dir)
    if cases is not None and set(cases) - {p.name for p in folders}:
        raise ValueError("Unknown case. Check cases.json")
    # Execution options stay outside the stored experiment settings so either mode can resume.
    try:
        for folder in folders:
            if cases is None or folder.name in cases:
                print(f"Stage 2  |  {folder.name}", flush=True)
                with database(profile, folder) as db:
                    run(db, profile, setup, plan_only=plan_only, workers=workers if parallel else 1,
                        verify_parallel=verify_parallel)
    except KeyboardInterrupt:
        print("\nStopped. Relaunch to resume from the last committed batch.")


if __name__ == "__main__":
    profile = "long"            # Use the same profile as generate_embedding_candidates
    output_dir = None
    original_suite = False
    validation_cd = True         # Match generate_embedding_candidates

    parallel = False             # False runs serially
    workers = 8
    verify_parallel = True
    plan_only = False           # True prints counts without sampling
    cases = None                # Or e.g. ["dispatch9", "anchor12"]
    widths = list(STUDY_WIDTHS)
    audit_modes = ["baseline", "longer", "random_order", "pt"]
    sweep_multiplier = 4
    replicas = 8

    if profile == "quick":
        reads, sweeps, seeds = 50, 100, [301, 302]
        audit_reads, audit_seeds = 32, [401, 402]
        pt_sweeps, tail_sweeps = 30, 2
    else:
        reads, sweeps, seeds = 500, 1000, list(range(501, 506))
        audit_reads, audit_seeds = 200, list(range(601, 606))
        pt_sweeps, tail_sweeps = 300, 12

    if original_suite:
        original_experiment(profile, output_dir, parallel, workers, verify_parallel, plan_only, cases)
    else:
        setup = dict(version=2, reads=reads, sweeps=sweeps, seeds=seeds, widths=widths,
                     audit_modes=audit_modes, audit_reads=audit_reads, audit_seeds=audit_seeds,
                     sweep_multiplier=sweep_multiplier, replicas=replicas, pt_sweeps=pt_sweeps,
                     tail_sweeps=tail_sweeps)
        if validation_cd:
            output_dir = output_dir or CD_ROOT
            setup.update(study=CD_STUDY, widths=list(CD_WIDTHS), audit_modes=[], audit_seeds=[], **cd_sampling(profile))
        folders = study_cases(profile, output_dir)
        if cases is not None and set(cases) - {p.name for p in folders}:
            raise ValueError("Unknown case. Check cases.json")
        try:
            for folder in folders:
                if cases is None or folder.name in cases:
                    print(f"Stage 2  |  {folder.name}", flush=True)
                    with database(profile, folder) as db:
                        run_study(db, profile, setup, plan_only=plan_only, workers=workers if parallel else 1,
                                  verify_parallel=verify_parallel)
        except KeyboardInterrupt:
            print("\nStopped. Relaunch to resume from the last committed batch.")
