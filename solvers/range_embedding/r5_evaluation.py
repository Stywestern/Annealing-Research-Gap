"""Research question A. Compare allocations of one logical problem.

Build one Spectrum per small logical BQM. Generate candidates separately for
each topology, then run theory() on the entire pool before sampling. Use
sample_pair() with the same seed schedule for each candidate. Aggregate seeds
before comparing objectives within a problem.

    objective = EmbeddingObjective(model, qpu.programming)
    report = assess_objective(objective, problems, ground_pct, reference_index=0)

Here problems[0] is the Ocean control and ground_pct contains one rate per
candidate or one row of matched seed rates per candidate. Keep the same
objective and bounds across the layouts of one logical problem.

Run the local checks with python -m solvers.range_embedding.r5_evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from time import perf_counter_ns

import dimod
import numpy as np

from solvers.simulated_quantum_annealing.s1_hardware import IsingArrays
from solvers.simulated_quantum_annealing.s2_embedding import EmbeddedProblem
from solvers.range_embedding.r1_model import PhysicalModel, reconstruct
from solvers.range_embedding.r2_objectives import EmbeddingObjective, ObjectiveValues, evaluate


# ============================================================================
# 1. Candidate generation
# ============================================================================

@dataclass
class Candidate:
    topology: str
    fields: str
    couplers: str
    strength_index: int
    allocation_seed: int
    shuffle_seed: int | None
    problem: EmbeddedProblem
    placement: str = "base"


def candidates(model: PhysicalModel, *, topology="fixed", strengths=(None,),
               rules=("uniform", "level", "concentrated", "random"),
               draws=1, shuffles=0, seed=0, modes=("joint",), deduplicate=True):
    """Yield distinct physical BQMs, including the original placements.

    draws controls the number of independent random splits. Each split and
    placement is repeated across strengths. None uses the emulator's UTC.
    The first recipe wins when different rules produce the same model.
    Disable deduplication to save every recipe against a shared physical ID.
    """
    if draws < 1 or shuffles < 0:
        raise ValueError("Require draws >= 1 and shuffles >= 0")

    strengths = tuple(strengths)
    modes = tuple(modes)
    if set(modes) - {"fields", "couplers", "joint"}:
        raise ValueError("Unknown shuffle mode")
    seen = set()
    for fields, couplers in product(rules, repeat=2):
        count = draws if "random" in (fields, couplers) else 1
        for draw in range(count):
            seeds = np.random.SeedSequence([seed, draw]).generate_state(shuffles + 1)
            split_seed = int(seeds[0])
            for index, strength in enumerate(strengths):
                base = model.allocate(fields=fields, couplers=couplers,
                                      chain_strength=strength, seed=split_seed)
                placements = [("base", None), *product(modes, map(int, seeds[1:]))]
                for mode, placement in placements:
                    p = base if placement is None else model.shuffle(
                        base, seed=placement, fields=mode != "couplers", couplers=mode != "fields"
                    )
                    item = Candidate(topology, fields, couplers, index, split_seed, placement, p, mode)
                    if not deduplicate:
                        yield item
                        continue
                    h = tuple(sorted(p.physical.linear.items()))
                    J = tuple(sorted((min(q, r), max(q, r), value)
                                     for q, r, value in p.physical.iter_quadratic()))
                    if (h, J) in seen:
                        continue
                    seen.add((h, J))
                    yield item


# ============================================================================
# 2. Exact logical reference
# ============================================================================

class Spectrum:
    """Enumerate once and reuse the same state order for every reconstruction.

    All energy comparisons use absolute tolerance in original logical units.
    Offsets are removed before computing gaps. Top fractions include every
    state tied at the boundary, so the selected set can exceed the fraction.
    """

    def __init__(self, logical, *, max_spins=18, atol=1e-9):
        self.logical = logical.change_vartype(dimod.SPIN, inplace=False)
        self.logical.offset = 0.
        self.labels = list(self.logical.variables)
        n = len(self.labels)
        if not 1 <= n <= max_spins:
            raise ValueError(f"Exact enumeration requires 1 to {max_spins} spins, got {n}")
        if not np.isfinite(atol) or atol < 0:
            raise ValueError("atol must be finite and nonnegative")

        self.atol = atol
        codes = np.arange(1 << n, dtype=np.uint64)
        self.states = np.empty((len(codes), n), dtype=np.int8)
        for i in range(n):
            self.states[:, i] = ((codes >> i) & 1).astype(np.int8) * 2 - 1

        self.energy = self.logical.energies((self.states, self.labels))
        self.order = np.argsort(self.energy, kind="stable")
        self.minimum = float(self.energy[self.order[0]])
        self.ground = self.energy <= self.minimum + atol

    def check(self, logical):
        other = logical.change_vartype(dimod.SPIN, inplace=False)
        other.offset = 0.
        if not self.logical.is_equal(other):
            raise ValueError("Spectrum and candidate must describe the same logical problem")

    def cutoff(self, fraction):
        if not 0 < fraction <= 1:
            raise ValueError("Top fraction must lie in (0, 1]")
        index = int(np.ceil(fraction * len(self.energy))) - 1
        return float(self.energy[self.order[index]]) + self.atol

    def compare(self, effective, *, fraction=0.01, low_states=64):
        """Exact ground-set overlap and ordering within the original low-energy set.

        Rank 1 means at least one original optimum remains minimal. Precision
        distinguishes a unique preserved optimum from a large artificial tie.
        Pair statistics exclude original ties and use at most low_states states.
        """
        if low_states < 2:
            raise ValueError("Use at least two low-energy states")
        if effective.vartype is not dimod.SPIN or set(effective.variables) != set(self.labels):
            raise ValueError("Expected a SPIN model on the reference variables")

        bqm = effective.copy()
        bqm.offset = 0.
        actual = bqm.energies((self.states, self.labels))
        best = actual.min()
        ground = actual <= best + self.atol
        common = int(np.count_nonzero(self.ground & ground))
        best_original = actual[self.ground].min()

        top = self.energy <= self.cutoff(fraction)
        k = int(np.ceil(fraction * len(actual))) - 1
        actual_top = actual <= np.partition(actual, k)[k] + self.atol
        overlap = np.count_nonzero(top & actual_top)

        low = self.order[:low_states]
        i, j = np.triu_indices(len(low), k=1)
        gap = self.energy[low[j]] - self.energy[low[i]]
        changed = actual[low[j]] - actual[low[i]]
        distinct = gap > self.atol
        delta = changed[distinct]
        return {
            "ground_count": int(self.ground.sum()),
            "programmed_ground_count": int(ground.sum()),
            "ground_recall": float(common / self.ground.sum()),
            "ground_precision": float(common / ground.sum()),
            "best_ground_rank": 1 + int(np.count_nonzero(actual < best_original - self.atol)),
            "ground_regret": float(self.energy[ground].min() - self.minimum),
            "mean_ground_regret": float(self.energy[ground].mean() - self.minimum),
            "worst_ground_regret": float(self.energy[ground].max() - self.minimum),
            "top_recall": float(overlap / top.sum()),
            "top_precision": float(overlap / actual_top.sum()),
            "distinct_pairs": int(delta.size),
            "reversed_fraction": float(np.mean(delta < -self.atol)) if delta.size else None,
            "tied_fraction": float(np.mean(np.abs(delta) <= self.atol)) if delta.size else None,
            "gap_mae": float(np.mean(np.abs(delta - gap[distinct]))) if delta.size else None,
        }

    def boltzmann(self, effective, beta, *, fraction=0.01):
        """Equilibrium reference in programmed units, without enumeration of broken chains."""
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        if effective.vartype is not dimod.SPIN or set(effective.variables) != set(self.labels):
            raise ValueError("Expected the reference spins")
        energy = effective.energies((self.states, self.labels))
        weights = np.exp(-beta * (energy - energy.min()))
        weights /= weights.sum()
        return {
            "ground_pct": float(100 * weights[self.ground].sum()),
            "top_pct": float(100 * weights[self.energy <= self.cutoff(fraction)].sum()),
            "mean_excess": float(weights @ (self.energy - self.minimum)),
        }

    def histogram(self, samples):
        """Sparse state counts indexed by the little-endian codes used by self.states."""
        if samples.vartype is not dimod.SPIN or set(samples.variables) != set(self.labels):
            raise ValueError("Expected SPIN reads on the reference variables")
        columns = [samples.variables.index(v) for v in self.labels]
        codes = ((samples.record.sample[:, columns] + 1) // 2) @ (1 << np.arange(len(columns)))
        counts = np.bincount(codes, weights=samples.record.num_occurrences)
        return {int(i): int(counts[i]) for i in np.flatnonzero(counts)}

    def score(self, samples, *, fraction=0.01):
        """Score SPIN reads against original energies, honoring aggregated counts."""
        if samples.vartype is not dimod.SPIN or set(samples.variables) != set(self.labels):
            raise ValueError("Expected SPIN reads on the reference variables")
        weights = samples.record.num_occurrences
        reads = int(weights.sum())
        if reads == 0:
            raise ValueError("No reads to score")

        energy = self.logical.energies((samples.record.sample, list(samples.variables)))
        excess = energy - self.minimum
        return {
            "reads": reads,
            "unique": len(np.unique(samples.record.sample, axis=0)),
            "ground_pct": float(100 * np.average(excess <= self.atol, weights=weights)),
            "top_pct": float(100 * np.average(energy <= self.cutoff(fraction), weights=weights)),
            "best_excess": float(excess.min()),
            "mean_excess": float(np.average(excess, weights=weights)),
        }


# ============================================================================
# 3. Programming fidelity and paired sampling
# ============================================================================

def theory(problem, qpu, spectrum=None, *, fraction=0.01, low_states=64,
           include_cuts=False, seed=0, objective: EmbeddingObjective | None = None, include_objective=True):
    """Experiment A. Evaluate DAC and group correction without sampling or ICE.

    The objective components do not require a spectrum. Supply the fixed
    search objective to apply its bounds to this same programming cycle.
    """
    if spectrum is not None:
        spectrum.check(problem.logical)
    cycle = qpu.program(problem, seed=seed)
    limit = objective.max_chain_length if objective is not None else 16
    result = evaluate(problem, qpu.hardware, cycle, include_cuts=include_cuts, max_chain_length=limit,
                      include_objective=include_objective or objective is not None)
    if objective is not None:
        values = ObjectiveValues(**result["objective"])
        result["loss"] = objective.loss(values)
        result["eligible"] = bool(np.isfinite(result["loss"]))
    if spectrum is not None:
        effective = reconstruct(problem, cycle, "corrected", original_units=True)
        result["exact"] = spectrum.compare(effective, fraction=fraction, low_states=low_states)
    return result


def intact_reads(problem, program, sampler, *, num_reads, seed, stage="corrected"):
    """Experiment B alone. Compare scaled, corrected or noisy intact models."""
    effective = reconstruct(problem, program, stage)
    ar = IsingArrays.from_bqm(effective)
    reads = sampler.sample(ar, num_reads=num_reads, seed=seed)
    return dimod.SampleSet.from_samples((reads, ar.labels), dimod.SPIN, energy=ar.energies(reads))


def sample_pair(problem, qpu, spectrum, *, seed, num_reads=1000, keep_counts=False,
                reads_per_programming=100, fraction=0.01, chain_break_method="majority"):
    """Experiments B and C. Reuse every realized Hamiltonian for both samplers.

    The physical run produces the programming cycles. Replay each cycle with
    intact chains at its programmed scale, using the same sampler and seed.
    Raw physical results include chain resolution and exclude descent.
    """
    spectrum.check(problem.logical)
    if chain_break_method == "discard":
        raise ValueError("Paired comparisons require a resolution method retaining all reads")

    run = qpu.sample(problem, seed=seed, num_reads=num_reads,
                     reads_per_programming=reads_per_programming, keep_programs=True,
                     chain_break_method=chain_break_method, output_vartype=dimod.SPIN,
                     postprocess="raw", include_provenance=False)
    blocks = []
    for cycle, program in zip(run.cycles, run.programs, strict=True):
        blocks.append(intact_reads(problem, program, qpu.sampler, stage="noisy",
                                   num_reads=cycle.num_reads, seed=cycle.sampler_seed))

    breaks = run.chain_breaks["raw"]
    logical = dimod.concatenate(blocks)
    physical = run.raw_sampleset
    result = {
        "seed": seed,
        "cycles": len(blocks),
        "intact": spectrum.score(logical, fraction=fraction),
        "physical": spectrum.score(physical, fraction=fraction),
        "intact_reads_pct": 100. - breaks["reads_with_a_break_pct"],
        "mean_break_fraction": breaks["mean"],
    }
    if keep_counts:
        result["counts"] = {"intact": spectrum.histogram(logical),
                            "physical": spectrum.histogram(physical)}
    broken = physical.record.chain_break_fraction > 0
    for name, mask in (("unbroken_reads", ~broken), ("broken_reads", broken)):
        subset = dimod.SampleSet(physical.record[mask], physical.variables, {}, dimod.SPIN)
        result[name] = spectrum.score(subset, fraction=fraction) if len(subset) else None
        if keep_counts:
            result["counts"][name] = spectrum.histogram(subset) if len(subset) else {}
    return result


# ============================================================================
# 4. Objective selection and computational cost
# ============================================================================

def _ranks(values):
    """Average ranks for tied observations."""
    _, index, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[index]


def _spearman(preference, utility):
    if len(preference) < 2 or preference.max() == preference.min() or not np.ptp(utility):
        return None
    return float(np.corrcoef(_ranks(preference), _ranks(utility))[0, 1])


def compare_objective(scores, quality, *, minimize=True, higher_quality=True):
    """Compare one objective against seed-averaged quality on one problem.

    Supply one observation per candidate. Positive Spearman correlation
    indicates agreement. Tied winners receive their mean quality so that
    candidate order cannot influence selection. Rejections (+inf for loss)
    share the worst rank and never win. Regret uses the entire original pool.
    """
    x = np.asarray(scores, dtype=float)
    y = np.asarray(quality, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("Supply matching, nonempty vectors")
    preference = -x if minimize else x
    utility = y if higher_quality else -y
    if np.isnan(preference).any() or np.isposinf(preference).any() or not np.isfinite(y).all():
        raise ValueError("Supply finite outcomes and finite scores or a worst-rank rejection")

    eligible = np.isfinite(preference)
    winners = eligible & np.isclose(preference, preference.max(), rtol=1e-12, atol=1e-15)
    preference = np.where(winners, preference.max(), preference)

    return {
        "candidates": len(x),
        "eligible": int(eligible.sum()),
        "spearman": _spearman(preference, utility),
        "eligible_spearman": _spearman(preference[eligible], utility[eligible]),
        "winners": int(winners.sum()),
        "selected_quality": float(y[winners].mean()) if winners.any() else None,
        "pool_mean": float(y.mean()),
        "best_quality": float(y[np.argmax(utility)]),
        "regret": float(utility.max() - utility[winners].mean()) if winners.any() else None,
    }


def benchmark(objective, problems, *, repeats=5):
    """Median wall time per candidate over repeated passes after one warm-up.

    Time everything inside objective(problem). Include programming there
    when measuring the full cost of a programming-dependent search score.
    """
    pool = tuple(problems)
    if not pool or repeats < 1:
        raise ValueError("Supply candidates and at least one timing pass")

    for problem in pool:
        objective(problem)

    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for problem in pool:
            objective(problem)
        times.append((perf_counter_ns() - start) / len(pool))

    ns = float(np.median(times))
    return {"microseconds_per_candidate": ns / 1e3, "projected_seconds_100k": ns / 1e4}


def assess_objective(objective, problems, quality, *, higher_quality=True, reference_index=None, repeats=3):
    """Check predictive value and cost of any deterministic lower-is-better callable.

    Use distinct candidates with equal read budgets. Pass a vector of outcomes
    or a candidate-by-seed matrix. Positive gains favor the selected candidates.
    For saved rows use ObjectiveValues(row.error, row.max_imbalance, row.scale)
    and pass objective.loss with repeats=0. Scores never see measured quality.
    """
    pool = tuple(problems)
    y = np.asarray(quality, dtype=float)
    if y.ndim == 2 and y.shape[1]:
        y = y.mean(axis=1)
    if y.shape != (len(pool),) or not pool or repeats < 0:
        raise ValueError("Supply one outcome per candidate and a nonnegative timing count")
    scores = [objective(problem) for problem in pool]
    result = compare_objective(scores, y, higher_quality=higher_quality)
    selected = result["selected_quality"]
    direction = 1 if higher_quality else -1
    result["gain_over_pool"] = None if selected is None else direction * (selected - result["pool_mean"])
    if reference_index is not None:
        reference = float(y[reference_index])
        result["reference_quality"] = reference
        result["gain_over_reference"] = None if selected is None else direction * (selected - reference)
    if repeats:
        result.update(benchmark(objective, pool, repeats=repeats))
    return result


# ============================================================================
# 5. Local checks on analytically known spectra and synthetic reads
# ============================================================================

if __name__ == "__main__":
    # Energies in increasing order are -3, -1, 1, 3 before adding the offset.
    logical = dimod.BinaryQuadraticModel.from_ising({"x": 2., "y": 1.}, {}, offset=17.)
    spectrum = Spectrum(logical)
    np.testing.assert_allclose(spectrum.energy[spectrum.order], [-3., -1., 1., 3.])

    identical = spectrum.compare(logical)
    assert identical["ground_precision"] == identical["ground_recall"] == 1.
    assert identical["distinct_pairs"] == 6
    assert identical["gap_mae"] == 0.
    print("Original spectrum", identical)

    # Erasing y leaves two ground states and turns two strict preferences into ties.
    erased = dimod.BinaryQuadraticModel.from_ising({"y": 0., "x": 2.}, {})
    tied = spectrum.compare(erased)
    assert tied["best_ground_rank"] == 1
    assert tied["ground_recall"] == 1. and tied["ground_precision"] == 0.5
    assert tied["top_recall"] == 1. and tied["top_precision"] == 0.5
    assert np.isclose(tied["tied_fraction"], 2 / 6)
    assert tied["mean_ground_regret"] == 1. and tied["worst_ground_regret"] == 2.
    uniform = spectrum.boltzmann(logical, 0.)
    assert uniform["ground_pct"] == 25. and uniform["mean_excess"] == 3.
    assert np.isclose(spectrum.boltzmann(erased, 100.)["ground_pct"], 50.)
    print("Erased field", tied)

    reversed_model = dimod.BinaryQuadraticModel.from_ising({"y": -1., "x": -2.}, {})
    reverse = spectrum.compare(reversed_model)
    assert reverse["best_ground_rank"] == 4
    assert reverse["reversed_fraction"] == 1. and reverse["ground_regret"] == 6.
    print("Reversed spectrum", reverse)

    # Swapped columns and deliberately meaningless sample energies.
    reads = dimod.SampleSet.from_samples(
        ([[-1, -1], [1, -1], [1, 1]], ["y", "x"]), dimod.SPIN,
        energy=[0., 0., 0.], num_occurrences=[2, 1, 1], sort_labels=False,
    )
    quality = spectrum.score(reads, fraction=0.5)
    assert quality["reads"] == 4 and quality["unique"] == 3
    assert quality["ground_pct"] == 50. and quality["top_pct"] == 75.
    assert quality["mean_excess"] == 2.
    assert spectrum.histogram(reads) == {0: 2, 2: 1, 3: 1}
    print("Weighted reads", quality)

    comparison = compare_objective([1, 1, 3], [90, 70, 20])
    assert comparison["winners"] == 2 and comparison["selected_quality"] == 80.
    assert comparison["regret"] == 10.
    assert np.isclose(comparison["spearman"], np.sqrt(3) / 2)
    assert compare_objective([1, 1], [4, 7])["spearman"] is None
    assert compare_objective([1, 2], [3, 1], minimize=False, higher_quality=False)["regret"] == 0.
    print("Objective selection", comparison)

    # Compare a score against independently enumerated ground-state precision.
    from solvers.simulated_quantum_annealing.s1_hardware import Hardware, ProgrammingConfig

    hw = Hardware.ideal_zephyr(m=2)
    a, b, c = next((a, b, c) for a, b in hw.graph.edges for c in hw.graph[a] if c in hw.graph[b])
    logical = dimod.BinaryQuadraticModel.from_ising({"x": 2., "y": -.5}, {("x", "y"): 4.})
    model = PhysicalModel(logical, hw, {"x": [a, b], "y": [c]})
    config = ProgrammingConfig(dac_step_h=1., dac_step_j=.25)
    pool = [model.ocean(chain_strength=4.), model.allocate(fields="concentrated", chain_strength=4.),
            model.allocate(chain_strength=8.)]
    objective = EmbeddingObjective(model, config, min_scale=.5, max_imbalance=.25)
    spectrum = Spectrum(logical)
    programmed = [reconstruct(p, model.program(p, config), original_units=True) for p in pool]
    precision = [spectrum.compare(p)["ground_precision"] for p in programmed]
    np.testing.assert_allclose(precision, [.5, 1., .5])
    report = assess_objective(objective, pool, precision, reference_index=0)
    assert report["eligible"] == 2 and report["winners"] == 1
    assert np.isclose(report["eligible_spearman"], 1.)
    assert report["gain_over_reference"] == .5 and report["regret"] == 0.
    print("Exact precision and scoring cost", report)

    # Replay the same measurements with two matched seed outcomes per candidate.
    cached = [objective.measure(p) for p in pool]
    report = assess_objective(objective.loss, cached, [[4, 6], [2, 4], [0, 2]],
                              higher_quality=False, reference_index=0, repeats=0)
    assert report["gain_over_reference"] == 2. and report["regret"] == 2.
    rejected = compare_objective([np.inf, np.inf], [1., 2.])
    assert not rejected["eligible"] and not rejected["winners"] and rejected["selected_quality"] is None
    assert rejected["spearman"] is None and rejected["eligible_spearman"] is None
    print("All r5_evaluation checks passed.")
