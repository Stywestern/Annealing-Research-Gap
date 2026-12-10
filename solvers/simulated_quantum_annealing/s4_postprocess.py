"""
Physical and logical postprocessing of embedded Ising samples.

Available stages:

    raw         Chain resolution.
    physical    Physical descent followed by chain resolution.
    logical     Chain resolution followed by logical descent.
    both        Physical descent, chain resolution and logical descent.

Physical descent uses the intended physical Hamiltonian.
Logical descent uses the original logical Hamiltonian.

All stages originate from the same physical samples.
"""

from __future__ import annotations

import time

from dataclasses import dataclass

import dimod
import numpy as np
import scipy.sparse as sp

from dwave.embedding import MinimizeEnergy, unembed_sampleset

if __package__:
    from .s1_hardware import IsingArrays
    from .s2_embedding import EmbeddedProblem
else:
    from s1_hardware import IsingArrays
    from s2_embedding import EmbeddedProblem


# ============================================================================
# 1. Configuration and numerical utilities
# ============================================================================

CHAIN_BREAK_METHODS = ("majority", "weighted", "discard", "minimize_energy")

POSTPROCESS_STAGES = ("raw", "physical", "logical", "both")


@dataclass(frozen=True)
class DescentConfig:
    """
    Numerical settings shared by physical and logical descent.

    tol_rel          Improvement threshold relative to the model scale.
    tol_abs          Optional absolute threshold replacing tol_rel.
    max_steps        Maximum one-spin moves per read in each descent pass.
    tie_break        Select the first or a random equally good move.
    two_flip         Enable coupled two-spin moves.
    two_flip_rounds  Maximum number of two-spin improvement rounds.
    pair_chunk       Number of reads evaluated together during pair search.
    refresh_every    Recalculate local fields after this many iterations.
    """

    tol_rel: float = 1e-9
    tol_abs: float | None = None

    max_steps: int | None = None
    tie_break: str = "first"

    two_flip: bool = False
    two_flip_rounds: int = 20

    pair_chunk: int = 32
    refresh_every: int = 64

    def __post_init__(self):
        if not np.isfinite(self.tol_rel) or self.tol_rel < 0:
            raise ValueError("tol_rel must be finite and non-negative")

        if self.tol_abs is not None:
            if not np.isfinite(self.tol_abs) or self.tol_abs < 0:
                raise ValueError("tol_abs must be finite and non-negative")

        if self.tie_break not in ("first", "random"):
            raise ValueError("tie_break must be 'first' or 'random'")

        settings = {
            "two_flip_rounds": self.two_flip_rounds,
            "pair_chunk": self.pair_chunk,
            "refresh_every": self.refresh_every,
        }

        if self.max_steps is not None:
            settings["max_steps"] = self.max_steps

        for name, value in settings.items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")

    def describe(self):
        return {
            "tol_rel": self.tol_rel,
            "tol_abs": self.tol_abs,
            "max_steps": self.max_steps,
            "tie_break": self.tie_break,
            "two_flip": self.two_flip,
            "two_flip_rounds": self.two_flip_rounds,
            "pair_chunk": self.pair_chunk,
            "refresh_every": self.refresh_every,
        }


def _validate_samples(samples, n):
    """Validate a matrix of physical or logical Ising spins."""

    samples = np.asarray(samples)

    if samples.ndim != 2 or samples.shape[1] != n:
        raise ValueError(f"Expected samples with shape (num_reads, {n})")

    if not np.all((samples == 1) | (samples == -1)):
        raise ValueError("Samples must contain only -1 and +1")

    return samples.astype(np.int8, copy=False)


def _energies(ar, samples, chunk=64):
    """Calculate energies in batches to limit temporary memory usage."""

    energy = np.empty(len(samples), dtype=float)

    for start in range(0, len(samples), chunk):
        stop = start + chunk
        energy[start:stop] = ar.energies(samples[start:stop])

    return energy


def _coupling_matrix(ar):
    """Symmetric sparse interaction matrix in double precision."""

    n = ar.n_qubits

    rows = np.concatenate([ar.rows, ar.cols])
    cols = np.concatenate([ar.cols, ar.rows])
    values = np.concatenate([ar.J, ar.J])

    return sp.csr_matrix((values, (rows, cols)), shape=(n, n), dtype=float)


# ============================================================================
# 2. Greedy energy descent
# ============================================================================

class GreedyDescent:
    """
    Steepest descent for a physical or logical Ising Hamiltonian.

    The best improving single-spin move is applied independently to each
    read until no improving move remains or the step limit is reached.

    Optionally, coupled two-spin moves can be used to escape one-spin
    local minima.
    """

    def __init__(self, config=None):
        self.config = config if config is not None else DescentConfig()

    # ------------------------------------------------------------------------
    # Single-spin descent
    # ------------------------------------------------------------------------

    def _one_flip(self, spins, J, Jc, h, tol, cap, rng):
        """
        Perform single-spin descent in place.

        spins has shape (number of spins, number of reads).

        The energy reduction from flipping spin i is:

            gain_i = 2 s_i (h_i + sum_j J_ij s_j)
        """

        n, reads = spins.shape

        steps = np.zeros(reads, dtype=int)
        fields = h[:, None] + J @ spins

        for step in range(cap):

            # Recalculate the fields periodically to limit numerical drift.
            if step and step % self.config.refresh_every == 0:
                fields = h[:, None] + J @ spins

            gain = 2.0 * spins * fields
            best = gain.max(axis=0)

            if not np.any(best > tol):
                # Confirm convergence using freshly calculated fields.
                fields = h[:, None] + J @ spins

                gain = 2.0 * spins * fields
                best = gain.max(axis=0)

                if not np.any(best > tol):
                    break

            active = np.flatnonzero(best > tol)

            if self.config.tie_break == "first":
                chosen = gain.argmax(axis=0)

            else:
                # Randomize between numerically equivalent improving moves.
                eligible = (
                    (gain >= best[None, :] - 0.25 * tol)
                    & (gain > tol)
                )

                scores = np.where(eligible, rng.random(gain.shape), -1.0)
                chosen = scores.argmax(axis=0)

            indices = chosen[active]
            old = spins[indices, active].copy()

            # Apply one spin flip per active read.
            spins[indices, active] = -old

            # Update the local fields of neighboring spins.
            changes = Jc[:, indices].toarray()
            changes *= -2.0 * old[None, :]

            fields[:, active] += changes
            steps[active] += 1

        return steps

    # ------------------------------------------------------------------------
    # Coupled two-spin descent
    # ------------------------------------------------------------------------

    def _pair_pass(self, spins, ar, J, tol):
        """
        Apply the best improving coupled pair move to each eligible read.

        At a one-spin local minimum, an uncoupled pair cannot improve
        the energy because its gain is the sum of two nonpositive gains.
        """

        reads = spins.shape[1]
        changed = np.zeros(reads, dtype=bool)

        if not ar.n_couplers:
            return changed

        rows, cols = ar.rows, ar.cols

        fields = ar.h[:, None] + J @ spins
        gain = 2.0 * spins * fields

        chunk = self.config.pair_chunk

        for start in range(0, reads, chunk):
            stop = min(start + chunk, reads)

            s = spins[:, start:stop]
            g = gain[:, start:stop]

            # Correct for the shared interaction counted in both gains.
            pair_gain = (
                g[rows] + g[cols]
                - 4.0 * ar.J[:, None] * s[rows] * s[cols]
            )

            best = pair_gain.argmax(axis=0)
            columns = np.arange(stop - start)

            active = np.flatnonzero(pair_gain[best, columns] > tol)

            if not active.size:
                continue

            edges = best[active]
            selected = start + active

            spins[rows[edges], selected] *= -1
            spins[cols[edges], selected] *= -1

            changed[selected] = True

        return changed

    # ------------------------------------------------------------------------
    # Public descent interface
    # ------------------------------------------------------------------------

    def run(self, ar: IsingArrays, samples, rng=None):
        """
        Return the improved samples and a report describing this operation.

        Input samples are never modified.
        """

        start = time.perf_counter()

        config = self.config
        samples = _validate_samples(samples, ar.n_qubits)

        reads, n = samples.shape

        if config.tie_break == "random" and rng is None:
            raise ValueError("Random tie-breaking requires an RNG")

        if reads == 0 or n == 0:
            return samples.copy(), {
                "n_reads": reads,
                "n_spins": n,
                "flips": 0,
                "pair_moves": 0,
                "reads_changed": 0,
                "reads_not_converged": 0,
                "energy_drop_mean": None,
                "energy_increased_reads": 0,
                "seconds": time.perf_counter() - start,
            }

        J = _coupling_matrix(ar)
        Jc = J.tocsc()

        # Bound on the magnitude of the local field.
        incident = np.asarray(abs(J).sum(axis=1)).ravel()
        scale = float(np.max(np.abs(ar.h) + incident))

        # Tolerance is expressed in actual energy reduction units.
        tol = config.tol_abs if config.tol_abs is not None else 2.0 * config.tol_rel * scale

        cap = config.max_steps if config.max_steps is not None else 10 * n

        before = _energies(ar, samples)

        # Work in double precision, with one read per column.
        spins = samples.T.astype(float)

        steps = self._one_flip(spins, J, Jc, ar.h, tol, cap, rng)

        pair_moves = 0
        rounds = 0
        pair_converged = None

        # Optional two-spin improvement rounds.
        if config.two_flip and ar.n_couplers:
            pair_converged = False

            for _ in range(config.two_flip_rounds):
                rounds += 1

                # Pair moves are only meaningful after single-spin descent.
                gain = 2.0 * spins * (ar.h[:, None] + J @ spins)

                if np.any(gain.max(axis=0) > tol):
                    break

                changed = self._pair_pass(spins, ar, J, tol)

                if not changed.any():
                    pair_converged = True
                    break

                pair_moves += int(changed.sum())

                steps += self._one_flip(spins, J, Jc, ar.h, tol, cap, rng)

        # Final independent single-spin convergence check.
        gain = 2.0 * spins * (ar.h[:, None] + J @ spins)

        unconverged = gain.max(axis=0) > tol

        improved = spins.T.astype(np.int8)

        after = _energies(ar, improved)
        hamming = np.count_nonzero(samples != improved, axis=1)

        energy_tol = 1e-9 * np.maximum(1.0, np.abs(before))
        increased = after > before + energy_tol

        report = {
            "n_reads": reads,
            "n_spins": n,

            "scale": scale,
            "tol_used": float(tol),
            "max_steps_used": cap,

            "flips": int(steps.sum()) + 2 * pair_moves,
            "pair_moves": pair_moves,
            "two_flip_rounds_used": rounds,
            "two_flip_converged": pair_converged,

            "steps_mean": float(steps.mean()),
            "steps_max": int(steps.max()),

            "reads_changed": int(np.count_nonzero(hamming)),
            "reads_changed_pct": float(100.0 * np.mean(hamming > 0)),

            "reads_not_converged": int(unconverged.sum()),
            "one_flip_local_minima_pct": float(100.0 * np.mean(~unconverged)),

            "energy_before_mean": float(before.mean()),
            "energy_before_min": float(before.min()),
            "energy_after_mean": float(after.mean()),
            "energy_after_min": float(after.min()),

            "energy_drop_mean": float((before - after).mean()),
            "energy_increased_reads": int(increased.sum()),

            "hamming_mean": float(hamming.mean()),
            "hamming_mean_frac": float(hamming.mean() / n),
            "hamming_max": int(hamming.max()),

            "seconds": time.perf_counter() - start,
        }

        return improved, report


# ============================================================================
# 3. Chain-break measurements
# ============================================================================

def chain_indices(problem: EmbeddedProblem):
    """
    Return physical column indices for each logical variable.

    The ordering follows problem.variables.
    """

    positions = {q: i for i, q in enumerate(problem.ideal.labels)}

    return [
        np.asarray([positions[q] for q in problem.embedding[v]], dtype=int)
        for v in problem.variables
    ]


def broken_chains(samples, chains):
    """
    Binary matrix of shape (num_reads, num_logical_variables).

    True indicates that the corresponding chain contains both spin values.
    """

    broken = np.zeros((len(samples), len(chains)), dtype=bool)

    for i, indices in enumerate(chains):
        if len(indices) <= 1:
            continue

        first = samples[:, indices[0]]

        broken[:, i] = np.any(
            samples[:, indices[1:]] != first[:, None],
            axis=1,
        )

    return broken


def chain_break_statistics(broken, chains):
    """Calculate chain-break measurements before resolving any chains."""

    reads, logical = broken.shape

    multi = np.asarray([len(chain) > 1 for chain in chains], dtype=bool)

    if reads == 0 or logical == 0:
        return {
            "n_reads": reads,
            "n_chains": logical,
            "n_multi_qubit_chains": int(multi.sum()),
            "mean": None,
            "multi_qubit_mean": None,
            "reads_with_a_break_pct": None,
            "broken_chains_mean": None,
            "broken_chains_max": None,
            "per_chain": [],
        }

    counts = broken.sum(axis=1)

    return {
        "n_reads": reads,
        "n_chains": logical,
        "n_multi_qubit_chains": int(multi.sum()),

        "mean": float(broken.mean()),

        "multi_qubit_mean": (
            float(broken[:, multi].mean()) if multi.any() else 0.0
        ),

        "reads_with_a_break_pct": float(100.0 * np.mean(counts > 0)),
        "broken_chains_mean": float(counts.mean()),
        "broken_chains_max": int(counts.max()),

        "per_chain": broken.mean(axis=0).tolist(),
    }


# ============================================================================
# 4. Chain resolution
# ============================================================================

def physical_sampleset(problem, samples):
    """Score physical samples using the original ideal physical BQM."""

    labels = problem.ideal.labels

    energy = problem.physical.energies((samples, labels))

    return dimod.SampleSet.from_samples(
        (samples, labels),
        vartype=dimod.SPIN,
        energy=energy,
        sort_labels=False,
    )


def resolve_chains(problem, samples, chains, broken, method="majority", rng=None):
    """
    Convert physical spins into logical spins.

    majority          Majority vote, with +1 for ties.
    weighted          Random resolution proportional to spin frequency.
    discard           Remove reads containing any broken chain.
    minimize_energy   Ocean's logical energy-based chain resolution.

    The returned SampleSet retains the original physical read indices.
    """

    if method not in CHAIN_BREAK_METHODS:
        raise ValueError(f"Unknown chain-break method: {method}")

    if method == "weighted" and rng is None:
        raise ValueError("Weighted chain resolution requires an RNG")

    reads = len(samples)
    variables = problem.variables

    indices = np.arange(reads, dtype=int)
    fractions = broken.mean(axis=1) if len(chains) else np.zeros(reads)

    # Ocean's energy-based resolution already provides the logical samples.
    if method == "minimize_energy":

        target = physical_sampleset(problem, samples)
        resolver = MinimizeEnergy(problem.logical, problem.embedding)

        result = unembed_sampleset(
            target,
            problem.embedding,
            problem.logical,
            chain_break_method=resolver,
            chain_break_fraction=True,
        )

        if len(result) != reads:
            raise RuntimeError("Unexpected read count after energy-based resolution")

        positions = {v: i for i, v in enumerate(result.variables)}
        columns = [positions[v] for v in variables]

        logical = result.record.sample[:, columns].astype(np.int8)

    else:
        # Discard entire reads before constructing the logical samples.
        if method == "discard":
            indices = indices[~broken.any(axis=1)]

        logical = np.empty((len(indices), len(chains)), dtype=np.int8)

        for i, chain in enumerate(chains):

            if len(chain) == 1 or method == "discard":
                logical[:, i] = samples[indices, chain[0]]
                continue

            values = samples[np.ix_(indices, chain)]

            if method == "majority":
                vote = values.sum(axis=1)
                logical[:, i] = np.where(vote >= 0, 1, -1)

            elif method == "weighted":
                # Selecting a random chain member produces a probability
                # proportional to the observed frequency of each spin.
                choices = rng.integers(len(chain), size=len(indices))

                logical[:, i] = values[np.arange(len(indices)), choices]

    # Score every resolved sample against the original logical Hamiltonian.
    if len(indices):
        energy = problem.logical.energies((logical, variables))
    else:
        energy = np.empty(0, dtype=float)

    return dimod.SampleSet.from_samples(
        (logical, variables),
        vartype=dimod.SPIN,
        energy=energy,
        chain_break_fraction=fractions[indices],
        read_index=indices,
        sort_labels=False,
    )


# ============================================================================
# 5. Logical descent
# ============================================================================

def descend_sampleset(sampleset, logical_bqm, engine, rng=None):
    """
    Apply logical descent while preserving sample metadata and occurrences.

    The original chain-break measurements remain associated with the
    physical reads from which the logical samples were obtained.
    """

    if sampleset.vartype is not dimod.SPIN:
        raise ValueError("Logical descent requires SPIN samples")

    ar = IsingArrays.from_bqm(logical_bqm)

    positions = {v: i for i, v in enumerate(sampleset.variables)}
    columns = [positions[v] for v in ar.labels]

    samples = sampleset.record.sample[:, columns]

    improved, report = engine.run(ar, samples, rng=rng)

    if len(improved):
        energy = logical_bqm.energies((improved, ar.labels))
    else:
        energy = np.empty(0, dtype=float)

    # Preserve the original records, including read indices, occurrence
    # counts, chain-break fractions and any additional sample information.
    result = sampleset.copy()

    result.record.sample[:, columns] = improved
    result.record.energy[:] = energy

    result.info["postprocess_descent"] = report

    return result, report


# ============================================================================
# 6. Postprocessing result
# ============================================================================

@dataclass
class PostprocessResult:
    """
    Logical results and diagnostics from one postprocessing operation.

    All logical SampleSets use the requested output vartype.
    Physical SampleSets always use SPIN.
    """

    sampleset: dimod.SampleSet
    raw_sampleset: dimod.SampleSet

    stages: dict

    selected: str
    chain_break_method: str

    chain_breaks: dict
    reports: dict

    target_raw: dimod.SampleSet | None = None
    target_physical: dimod.SampleSet | None = None

    @property
    def physical_flips(self):
        return self.reports.get("physical", {}).get("flips", 0)

    @property
    def logical_flips(self):
        if self.selected == "logical":
            return self.reports.get("logical", {}).get("flips", 0)

        if self.selected == "both":
            return self.reports.get("both", {}).get("flips", 0)

        return 0

    @property
    def total_flips(self):
        physical = self.physical_flips if self.selected in ("physical", "both") else 0

        return physical + self.logical_flips

    def summary(self):
        """Lightweight statistics for all computed stages."""

        results = {}

        for name, ss in self.stages.items():
            energy = ss.record.energy
            counts = ss.record.num_occurrences

            results[name] = {
                "reads": int(counts.sum()),
                "records": len(ss),
                "minimum_energy": float(energy.min()) if len(ss) else None,
                "mean_energy": (
                    float(np.average(energy, weights=counts))
                    if len(ss) and counts.sum() else None
                ),
            }

        return results


# ============================================================================
# 7. Postprocessing pipeline
# ============================================================================

class Postprocessor:
    """
    Perform chain resolution and optional physical and logical descent.

    Default behavior returns the raw chain-resolved logical samples.
    """

    def __init__(self, config=None):
        self.config = config if config is not None else DescentConfig()
        self.engine = GreedyDescent(self.config)

    def describe(self):
        return {
            "descent": self.config.describe(),
            "physical_objective": "ideal_physical_bqm",
            "logical_objective": "original_logical_bqm",
        }

    def process(self, problem: EmbeddedProblem, samples, *,
                chain_break_method="majority", postprocess="raw",
                keep_stages=False, keep_target=False,
                output_vartype=dimod.BINARY, seed=0):
        """
        Process physical samples that have already been returned to their
        original gauge coordinates.

        postprocess:
            raw         Resolve chains only.
            physical    Perform physical descent before chain resolution.
            logical     Perform logical descent after chain resolution.
            both        Perform both descent stages.

        keep_stages:
            Calculate and return all four stages for comparison.

        keep_target:
            Retain physical SampleSets before and after physical descent.

        output_vartype:
            Vartype of the returned logical SampleSets.
        """

        # Preserve the previous convention that None means no descent.
        if postprocess is None:
            postprocess = "raw"

        if postprocess not in POSTPROCESS_STAGES:
            raise ValueError(f"Unknown postprocessing stage: {postprocess}")

        if chain_break_method not in CHAIN_BREAK_METHODS:
            raise ValueError(f"Unknown chain-break method: {chain_break_method}")

        if output_vartype not in (dimod.SPIN, dimod.BINARY):
            raise ValueError("output_vartype must be dimod.SPIN or dimod.BINARY")

        samples = _validate_samples(samples, problem.ideal.n_qubits)

        if not len(samples):
            raise ValueError("At least one physical read is required")

        # Independent random streams for each processing operation.
        sequence = np.random.SeedSequence(seed)

        raw_seq, physical_seq, decode_seq, logical_seq, both_seq = sequence.spawn(5)

        raw_rng = np.random.default_rng(raw_seq)
        physical_rng = np.random.default_rng(physical_seq)
        decode_rng = np.random.default_rng(decode_seq)
        logical_rng = np.random.default_rng(logical_seq)
        both_rng = np.random.default_rng(both_seq)

        chains = chain_indices(problem)

        stages = {}
        reports = {}
        chain_breaks = {}

        target_raw = None
        target_physical = None

        # --------------------------------------------------------------------
        # Raw samples
        # --------------------------------------------------------------------

        broken = broken_chains(samples, chains)

        chain_breaks["raw"] = chain_break_statistics(broken, chains)

        raw = resolve_chains(
            problem, samples, chains, broken,
            method=chain_break_method, rng=raw_rng,
        )

        stages["raw"] = raw

        if keep_target:
            target_raw = physical_sampleset(problem, samples)

        # --------------------------------------------------------------------
        # Physical descent
        # --------------------------------------------------------------------

        if keep_stages or postprocess in ("physical", "both"):

            improved, report = self.engine.run(
                problem.ideal, samples, rng=physical_rng
            )

            reports["physical"] = report

            broken_physical = broken_chains(improved, chains)

            chain_breaks["physical"] = chain_break_statistics(
                broken_physical, chains
            )

            physical = resolve_chains(
                problem, improved, chains, broken_physical,
                method=chain_break_method, rng=decode_rng,
            )

            stages["physical"] = physical

            if keep_target:
                target_physical = physical_sampleset(problem, improved)

        # --------------------------------------------------------------------
        # Logical descent of the raw samples
        # --------------------------------------------------------------------

        if keep_stages or postprocess == "logical":

            logical, report = descend_sampleset(
                raw, problem.logical, self.engine, rng=logical_rng
            )

            stages["logical"] = logical
            reports["logical"] = report

        # --------------------------------------------------------------------
        # Logical descent following physical descent
        # --------------------------------------------------------------------

        if keep_stages or postprocess == "both":

            both, report = descend_sampleset(
                stages["physical"], problem.logical, self.engine, rng=both_rng
            )

            stages["both"] = both
            reports["both"] = report

        # --------------------------------------------------------------------
        # Convert logical samples to the requested variable convention
        # --------------------------------------------------------------------

        if output_vartype is dimod.BINARY:
            stages = {
                name: ss.change_vartype(dimod.BINARY, inplace=False)
                for name, ss in stages.items()
            }

        if not keep_stages:
            stages = {
                name: ss for name, ss in stages.items()
                if name in ("raw", postprocess)
            }

        return PostprocessResult(
            sampleset=stages[postprocess],
            raw_sampleset=stages["raw"],
            stages=stages,

            selected=postprocess,
            chain_break_method=chain_break_method,

            chain_breaks=chain_breaks,
            reports=reports,

            target_raw=target_raw,
            target_physical=target_physical,
        )


# ============================================================================
# 8. Small standalone checks
# ============================================================================

if __name__ == "__main__":

    if __package__:
        from .s1_hardware import Hardware
        from .s2_embedding import build_embedding
    else:
        from s1_hardware import Hardware
        from s2_embedding import build_embedding

    # ------------------------------------------------------------------------
    # Single-spin descent
    # ------------------------------------------------------------------------

    ar = IsingArrays(
        labels=[0, 1],
        h=[-1.0, -0.5],
        rows=[0],
        cols=[1],
        J=[-0.2],
    )

    samples = np.array([
        [-1, -1],
        [-1,  1],
        [ 1, -1],
        [ 1,  1],
    ])

    engine = GreedyDescent()

    improved, report = engine.run(ar, samples)

    print("Original samples:")
    print(samples)

    print("\nImproved samples:")
    print(improved)

    print("\nEnergy before:", ar.energies(samples))
    print("Energy after: ", ar.energies(improved))

    assert np.all(improved == 1)
    assert report["flips"] == 4
    assert report["energy_increased_reads"] == 0
    assert report["reads_not_converged"] == 0

    # ------------------------------------------------------------------------
    # Two-spin descent
    # ------------------------------------------------------------------------

    # The state [-1, -1] is a one-spin local minimum.
    # Flipping both spins simultaneously reaches the lower-energy state.
    pair_model = IsingArrays(
        labels=[0, 1],
        h=[-0.2, -0.2],
        rows=[0],
        cols=[1],
        J=[-1.0],
    )

    initial = np.array([[-1, -1]])

    single, _ = engine.run(pair_model, initial)

    pair_engine = GreedyDescent(DescentConfig(two_flip=True))
    pair, report = pair_engine.run(pair_model, initial)

    print("\nOne-spin result:", single)
    print("Two-spin result:", pair)

    assert np.all(single == -1)
    assert np.all(pair == 1)
    assert report["pair_moves"] == 1

    # ------------------------------------------------------------------------
    # Small embedded problem
    # ------------------------------------------------------------------------

    hw = Hardware.ideal_zephyr(m=2)

    middle = next(q for q in hw.graph if hw.graph.degree[q] >= 2)
    left, right = list(hw.graph[middle])[:2]

    logical = dimod.BinaryQuadraticModel.from_ising(
        {"x": -0.4, "y": 0.2},
        {("x", "y"): -0.5},
    )

    embedding = {
        "x": [left, middle],
        "y": [right],
    }

    problem = build_embedding(logical, hw, embedding, chain_strength=2.0)

    # Specify physical samples by qubit label rather than assuming that
    # the physical BQM has a particular variable ordering.
    states = [
        {left:  1, middle:  1, right:  1},
        {left: -1, middle: -1, right: -1},
        {left:  1, middle: -1, right:  1},
        {left: -1, middle:  1, right: -1},
    ]

    samples = np.array([
        [state[q] for q in problem.ideal.labels]
        for state in states
    ])

    # ------------------------------------------------------------------------
    # All four postprocessing stages
    # ------------------------------------------------------------------------

    processor = Postprocessor()

    result = processor.process(
        problem, samples,
        postprocess="both",
        keep_stages=True,
        keep_target=True,
        output_vartype=dimod.SPIN,
        seed=42,
    )

    print("\nChain-break statistics:")
    print(result.chain_breaks)

    print("\nPostprocessing stages:")

    for name, ss in result.stages.items():
        print(f"\n{name.upper()}")
        print(ss)

    assert len(result.stages) == 4
    assert len(result.raw_sampleset) == 4

    assert np.isclose(result.chain_breaks["raw"]["mean"], 0.25)
    assert np.isclose(result.chain_breaks["raw"]["reads_with_a_break_pct"], 50.0)

    assert result.reports["physical"]["energy_increased_reads"] == 0
    assert result.reports["logical"]["energy_increased_reads"] == 0
    assert result.reports["both"]["energy_increased_reads"] == 0

    # ------------------------------------------------------------------------
    # Discarding broken chains must preserve the original break statistics
    # ------------------------------------------------------------------------

    discarded = processor.process(
        problem, samples,
        chain_break_method="discard",
        output_vartype=dimod.SPIN,
    )

    assert len(discarded.sampleset) == 2
    assert np.isclose(discarded.chain_breaks["raw"]["mean"], 0.25)
    assert np.array_equal(discarded.sampleset.record.read_index, [0, 1])

    print("\nDiscarded reads:", len(samples) - len(discarded.sampleset))

    # ------------------------------------------------------------------------
    # Reproducible weighted chain resolution
    # ------------------------------------------------------------------------

    first = processor.process(problem, samples, chain_break_method="weighted", seed=42)
    second = processor.process(problem, samples, chain_break_method="weighted", seed=42)

    assert np.array_equal(first.sampleset.record.sample, second.sampleset.record.sample)

    print("\nAll postprocessing checks passed.")