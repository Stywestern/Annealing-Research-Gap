"""
General-purpose emulated quantum processing unit.

The emulator coordinates the four underlying components:

    s1_hardware      Hardware definition and physical programming.
    s2_embedding     Embedding and physical Hamiltonian construction.
    s3_samplers      Sampling of the realized Hamiltonian.
    s4_postprocess   Chain resolution and classical postprocessing.

The emulator accepts arbitrary BQMs, externally supplied embeddings and
fully constructed EmbeddedProblem objects.

Application-specific formulation and solution decoding are handled
outside this module.
"""

from __future__ import annotations

import hashlib
import json
import time

from dataclasses import dataclass

import dimod
import numpy as np

if __package__:
    from .s1_hardware import (
        Hardware, Schedule, ProgrammingConfig, Programmer,
        ProgrammedProblem, random_gauge, undo_gauge,
    )

    from .s2_embedding import (
        EmbeddedProblem, build_embedding, find_embeddings, select_best,
    )

    from .s3_samplers import SAFreezeout

    from .s4_postprocess import (
        DescentConfig, Postprocessor, PostprocessResult,
        CHAIN_BREAK_METHODS, POSTPROCESS_STAGES,
    )

else:
    from s1_hardware import (
        Hardware, Schedule, ProgrammingConfig, Programmer,
        ProgrammedProblem, random_gauge, undo_gauge,
    )

    from s2_embedding import (
        EmbeddedProblem, build_embedding, find_embeddings, select_best,
    )

    from s3_samplers import SAFreezeout

    from s4_postprocess import (
        DescentConfig, Postprocessor, PostprocessResult,
        CHAIN_BREAK_METHODS, POSTPROCESS_STAGES,
    )


# ============================================================================
# 1. Numerical utilities
# ============================================================================

def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")

    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")

    return int(value)


def _json_default(value):
    """Convert common NumPy objects into serializable Python objects."""

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _seed(sequence):
    """Generate an integer seed accepted by the classical sampler."""

    rng = np.random.default_rng(sequence)

    return int(rng.integers(0, 2**31 - 1))


# ============================================================================
# 2. Programming cycle
# ============================================================================

@dataclass
class ProgrammingCycle:
    """
    Lightweight record of one hardware programming and sampling cycle.

    Complete physical Hamiltonians are retained separately when requested.
    """

    index: int
    first_read: int
    num_reads: int

    sampler_seed: int
    spin_reversal: bool

    scale_factor: float
    binding_constraint: str

    mapping: dict
    sampling: dict

    programming_seconds: float
    sampling_seconds: float

    @property
    def last_read(self):
        """Exclusive upper bound of the physical read indices."""

        return self.first_read + self.num_reads

    def summary(self):
        return {
            "index": self.index,
            "first_read": self.first_read,
            "num_reads": self.num_reads,

            "sampler_seed": self.sampler_seed,
            "spin_reversal": self.spin_reversal,

            "scale_factor": self.scale_factor,
            "binding_constraint": self.binding_constraint,

            "mapping": self.mapping,
            "sampling": self.sampling,

            "programming_seconds": self.programming_seconds,
            "sampling_seconds": self.sampling_seconds,
        }


# ============================================================================
# 3. Emulation result
# ============================================================================

@dataclass
class EmulationResult:
    """
    Result of a complete emulation run.

    The embedded problem and postprocessing result remain accessible for
    detailed inspection. Commonly used quantities are exposed directly.
    """

    problem: EmbeddedProblem
    processed: PostprocessResult

    cycles: list[ProgrammingCycle]
    info: dict

    programs: list[ProgrammedProblem] | None = None

    # ------------------------------------------------------------------------
    # Logical samples
    # ------------------------------------------------------------------------

    @property
    def sampleset(self):
        return self.processed.sampleset

    @property
    def raw_sampleset(self):
        return self.processed.raw_sampleset

    @property
    def stages(self):
        return self.processed.stages

    @property
    def selected_stage(self):
        return self.processed.selected

    # ------------------------------------------------------------------------
    # Physical samples
    # ------------------------------------------------------------------------

    @property
    def target_sampleset(self):
        if self.selected_stage in ("physical", "both"):
            return self.processed.target_physical

        return self.processed.target_raw

    @property
    def raw_target_sampleset(self):
        return self.processed.target_raw

    # ------------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------------

    @property
    def embedding(self):
        return self.problem.embedding

    @property
    def embedding_stats(self):
        return self.info["embedding"]

    @property
    def chain_strengths(self):
        """Actual ferromagnetic coupler magnitudes before hardware scaling."""

        return self.problem.physical_chain_strengths()

    @property
    def chain_strength(self):
        """Return a scalar only when all physical chain bonds are uniform."""

        ar = self.problem.ideal
        mask = self.problem.is_chain & (ar.J != 0)

        strengths = np.abs(ar.J[mask])

        if not strengths.size:
            return None

        if np.allclose(strengths, strengths[0], rtol=1e-12, atol=0.0):
            return float(strengths[0])

        return None

    # ------------------------------------------------------------------------
    # Hardware programming
    # ------------------------------------------------------------------------

    @property
    def scale_factors(self):
        return [cycle.scale_factor for cycle in self.cycles]

    @property
    def scale_factor(self):
        """Common scaling factor, when identical across programming cycles."""

        factors = self.scale_factors

        if not factors:
            return None

        if np.allclose(factors, factors[0], rtol=1e-12, atol=0.0):
            return factors[0]

        return None

    @property
    def num_cycles(self):
        return len(self.cycles)

    @property
    def num_reads(self):
        return sum(cycle.num_reads for cycle in self.cycles)

    @property
    def chain_breaks(self):
        return self.processed.chain_breaks

    @property
    def postprocess_reports(self):
        return self.processed.reports

    def cycle_for_read(self, read_index):
        """Identify the programming cycle associated with a physical read."""

        read_index = _integer(read_index, "read_index")

        for cycle in self.cycles:
            if cycle.first_read <= read_index < cycle.last_read:
                return cycle

        raise IndexError(f"Physical read {read_index} does not exist")

    def summary(self):
        """Short numerical overview of the experiment."""

        return {
            "logical_variables": self.problem.n_logical,
            "physical_qubits": self.problem.n_physical,

            "num_reads": self.num_reads,
            "programming_cycles": self.num_cycles,

            "scale_factor": self.scale_factor,
            "scale_min": min(self.scale_factors),
            "scale_max": max(self.scale_factors),

            "selected_stage": self.selected_stage,
            "chain_breaks": self.chain_breaks["raw"]["mean"],

            "stages": self.processed.summary(),
            "timing": self.info["timing"],
        }


# ============================================================================
# 4. Emulated QPU
# ============================================================================

class EmulatedQPU:
    """
    General-purpose emulated quantum annealer.

    A device is configured once and can subsequently receive multiple
    logical or embedded problems.

    Parameters
    ----------
    hardware
        Zephyr hardware definition. Defaults to the offline reference graph.

    programming
        DAC resolution and control-error configuration.

    sampler
        An initialized sampler using the same hardware object.

    postprocessing
        Numerical settings for physical and logical descent.

    seed
        Master random seed for reproducible experiments.
    """

    def __init__(self, hardware=None, programming=None, sampler=None,
                 postprocessing=None, seed=0):

        # A supplied sampler already owns a reference to its hardware.
        if hardware is None:
            hardware = sampler.hw if sampler is not None else Hardware.ideal_zephyr()

        if not isinstance(hardware, Hardware):
            raise TypeError("hardware must be a Hardware object")

        if programming is not None and not isinstance(programming, ProgrammingConfig):
            raise TypeError("programming must be a ProgrammingConfig object")

        if postprocessing is not None and not isinstance(postprocessing, DescentConfig):
            raise TypeError("postprocessing must be a DescentConfig object")

        self.hw = hardware

        # Hardware programming.
        self.programmer = Programmer(self.hw, programming)

        # Default classical sampler.
        if sampler is None:
            schedule = Schedule.from_csv()
            sampler = SAFreezeout(self.hw, schedule)

        if getattr(sampler, "hw", None) is not self.hw:
            raise ValueError("The sampler and programmer must use the same hardware object")

        if not callable(getattr(sampler, "sample", None)):
            raise TypeError("The supplied sampler must implement sample()")

        self.sampler = sampler

        # Chain resolution and classical postprocessing.
        self.processor = Postprocessor(postprocessing)

        # Independent master streams for sampling and standalone programming.
        self.seed = _integer(seed, "seed")

        self._run_count = 0
        self._program_count = 0

    # ------------------------------------------------------------------------
    # Device configuration
    # ------------------------------------------------------------------------

    @property
    def hardware(self):
        return self.hw

    @property
    def programming(self):
        return self.programmer.config

    @property
    def postprocessing(self):
        return self.processor.config

    @property
    def schedule(self):
        return self.sampler.schedule

    def _configuration(self):
        """Collect settings from the components that own them."""

        if callable(getattr(self.sampler, "describe", None)):
            sampler_info = self.sampler.describe()

        else:
            sampler_info = {"class": type(self.sampler).__name__}

        return {
            "programmer": self.programmer.provenance(),
            "schedule": self.schedule.provenance(),
            "sampler": sampler_info,
            "postprocessor": self.processor.describe(),
            "rng_scheme": "seedsequence_v1",
        }

    @staticmethod
    def _hash_configuration(config):
        encoded = json.dumps(
            config, sort_keys=True,
            separators=(",", ":"), default=_json_default,
        ).encode()

        return hashlib.sha256(encoded).hexdigest()

    def config_hash(self):
        """Stable identifier for the current device configuration."""

        return self._hash_configuration(self._configuration())

    def provenance(self):
        config = self._configuration()

        return {
            "class": type(self).__name__,
            "master_seed": self.seed,
            "config_hash": self._hash_configuration(config),
            **config,
        }

    # ------------------------------------------------------------------------
    # Random number generation
    # ------------------------------------------------------------------------

    def _sequence(self, seed, standalone=False):
        """
        Explicit seeds reproduce an experiment independently of call order.

        Without an explicit seed, each operation receives a new deterministic
        stream derived from the device's master seed.
        """

        if seed is not None:
            return np.random.SeedSequence(_integer(seed, "seed"))

        if standalone:
            index = self._program_count
            self._program_count += 1

            return np.random.SeedSequence(self.seed, spawn_key=(1, index))

        index = self._run_count
        self._run_count += 1

        return np.random.SeedSequence(self.seed, spawn_key=(0, index))

    # ------------------------------------------------------------------------
    # Embedding search
    # ------------------------------------------------------------------------

    def find_embeddings(self, logical_bqm, methods=("clique", "minorminer"),
                        seeds=(0, 1, 2), timeout=120.0, verbose=False):

        return find_embeddings(
            logical_bqm, self.hw,
            methods=methods,
            seeds=seeds,
            timeout=timeout,
            verbose=verbose,
        )

    def _prepare_problem(self, logical_bqm, embedding, chain_strength,
                         relative_chain_multiplier, builder, physical_bqm):

        # A completely constructed physical problem needs no rebuilding.
        if isinstance(logical_bqm, EmbeddedProblem):

            if any(value is not None for value in (
                embedding, chain_strength, relative_chain_multiplier,
                builder, physical_bqm,
            )):
                raise ValueError(
                    "An EmbeddedProblem cannot be combined with embedding "
                    "or physical model construction arguments"
                )

            return logical_bqm, None

        if not isinstance(logical_bqm, dimod.BinaryQuadraticModel):
            raise TypeError("Expected a BinaryQuadraticModel or EmbeddedProblem")

        # An externally constructed physical BQM already contains its
        # coefficient distribution and chain interactions.
        if physical_bqm is not None:

            if embedding is None:
                raise ValueError("A physical BQM requires its corresponding embedding")

            if any(value is not None for value in (
                chain_strength, relative_chain_multiplier, builder,
            )):
                raise ValueError(
                    "A supplied physical BQM cannot be combined with "
                    "chain-strength or builder arguments"
                )

            problem = EmbeddedProblem.from_physical(
                logical_bqm, physical_bqm, embedding, self.hw
            )

            return problem, None

        # Find a conventional embedding when none has been supplied.
        search = None

        if embedding is None:
            candidates = self.find_embeddings(logical_bqm)

            if not candidates:
                errors = [
                    attempt.get("error", "unknown failure")
                    for attempt in candidates.attempts
                ]

                raise RuntimeError(f"No valid embedding found: {errors}")

            chosen, embedding = select_best(candidates)
            search = candidates.report(chosen=chosen)

        # Build the ideal physical Hamiltonian.
        problem = build_embedding(
            logical_bqm, self.hw, embedding,
            chain_strength=chain_strength,
            relative_chain_multiplier=relative_chain_multiplier,
            builder=builder,
        )

        return problem, search

    def embed(self, logical_bqm, embedding=None, *, chain_strength=None,
              relative_chain_multiplier=None, builder=None, physical_bqm=None):
        """
        Prepare an ideal physical Hamiltonian without programming or sampling.
        """

        problem, _ = self._prepare_problem(
            logical_bqm, embedding, chain_strength,
            relative_chain_multiplier, builder, physical_bqm,
        )

        return problem

    # ------------------------------------------------------------------------
    # Hardware programming
    # ------------------------------------------------------------------------

    def program(self, problem, *, gauge=None, seed=None):
        """
        Perform one standalone programming operation.

        This is useful for studying hardware fidelity independently of any
        sampling or postprocessing procedure.
        """

        if not isinstance(problem, EmbeddedProblem):
            raise TypeError("program() expects an EmbeddedProblem")

        sequence = self._sequence(seed, standalone=True)
        rng = np.random.default_rng(sequence)

        return self.programmer.program(problem.ideal, rng=rng, gauge=gauge)

    # ------------------------------------------------------------------------
    # Individual programming cycle
    # ------------------------------------------------------------------------

    def _run_cycle(self, problem, index, first_read, num_reads,
                   sequence, spin_reversal, keep_programs):

        gauge_seq, ice_seq, sampler_seq = sequence.spawn(3)

        gauge_rng = np.random.default_rng(gauge_seq)
        ice_rng = np.random.default_rng(ice_seq)

        sampler_seed = _seed(sampler_seq)

        # Apply the gauge before hardware scaling and quantization.
        start = time.perf_counter()

        gauge = None

        if spin_reversal:
            gauge = random_gauge(problem.n_physical, gauge_rng)

        program = self.programmer.program(
            problem.ideal, rng=ice_rng, gauge=gauge
        )

        programming_seconds = time.perf_counter() - start

        # Sample the actual realized physical Hamiltonian.
        start = time.perf_counter()

        samples = self.sampler.sample(
            program.noisy, num_reads=num_reads, seed=sampler_seed
        )

        if samples.shape != (num_reads, problem.n_physical):
            raise RuntimeError("Sampler returned an unexpected sample shape")

        # Return every sample to the original physical coordinates.
        if gauge is not None:
            samples = undo_gauge(samples, gauge)

        sampling_seconds = time.perf_counter() - start

        # Capture the diagnostics before the next sampler invocation.
        sampling_info = dict(getattr(self.sampler, "last_info", {}))

        cycle = ProgrammingCycle(
            index=index,
            first_read=first_read,
            num_reads=num_reads,

            sampler_seed=sampler_seed,
            spin_reversal=spin_reversal,

            scale_factor=program.factor,
            binding_constraint=program.binding,

            mapping=program.diagnostics(),
            sampling=sampling_info,

            programming_seconds=programming_seconds,
            sampling_seconds=sampling_seconds,
        )

        return samples, cycle, program if keep_programs else None

    # ------------------------------------------------------------------------
    # Complete emulation
    # ------------------------------------------------------------------------

    def sample(self, logical_bqm, embedding=None, *,
               chain_strength=None, relative_chain_multiplier=None,
               builder=None, physical_bqm=None,
               num_reads=1000, reads_per_programming=100,
               spin_reversal=False, chain_break_method="majority",
               postprocess="raw", keep_stages=False, keep_target=False,
               keep_programs=False, output_vartype=dimod.BINARY,
               include_provenance=True, seed=None):
        """
        Execute a complete emulation experiment.

        logical_bqm
            Logical BQM or an already constructed EmbeddedProblem.

        embedding
            Optional mapping from logical variables to physical chains.

        builder
            Optional custom procedure for coefficient distribution.

        physical_bqm
            Optional complete physical SPIN BQM. Requires an embedding.

        num_reads
            Total number of physical samples requested.

        reads_per_programming
            Reads sharing one realization of hardware control errors.

        spin_reversal
            Generate a new random gauge for every programming cycle.

        postprocess
            "raw", "physical", "logical" or "both".

        keep_stages
            Retain all four postprocessing stages.

        keep_target
            Retain the physical SampleSets.

        keep_programs
            Retain the complete programmed Hamiltonians of every cycle.

        seed
            Optional experiment seed independent of previous calls.
        """

        start_total = time.perf_counter()

        # --------------------------------------------------------------------
        # Validate the experiment
        # --------------------------------------------------------------------

        num_reads = _integer(num_reads, "num_reads", minimum=1)

        reads_per_programming = _integer(
            reads_per_programming, "reads_per_programming", minimum=1
        )

        if postprocess is None:
            postprocess = "raw"

        if postprocess not in POSTPROCESS_STAGES:
            raise ValueError(f"Unknown postprocessing stage: {postprocess}")

        if chain_break_method not in CHAIN_BREAK_METHODS:
            raise ValueError(f"Unknown chain-break method: {chain_break_method}")

        if output_vartype not in (dimod.SPIN, dimod.BINARY):
            raise ValueError("output_vartype must be dimod.SPIN or dimod.BINARY")

        if seed is not None:
            seed = _integer(seed, "seed")

        # --------------------------------------------------------------------
        # 1. Construct or accept the embedded physical problem
        # --------------------------------------------------------------------

        start = time.perf_counter()

        problem, search = self._prepare_problem(
            logical_bqm, embedding, chain_strength,
            relative_chain_multiplier, builder, physical_bqm,
        )

        embedding_seconds = time.perf_counter() - start

        # --------------------------------------------------------------------
        # 2. Allocate independent experiment streams
        # --------------------------------------------------------------------

        sequence = self._sequence(seed)

        programming_seq, postprocess_seq = sequence.spawn(2)

        postprocess_seed = _seed(postprocess_seq)

        # --------------------------------------------------------------------
        # 3. Program and sample the physical problem
        # --------------------------------------------------------------------

        cycles = []
        programs = [] if keep_programs else None

        samples = np.empty(
            (num_reads, problem.n_physical), dtype=np.int8
        )

        start = time.perf_counter()

        for index, first in enumerate(range(0, num_reads, reads_per_programming)):

            reads = min(reads_per_programming, num_reads - first)

            cycle_seq = programming_seq.spawn(1)[0]

            batch, cycle, program = self._run_cycle(
                problem, index, first, reads,
                cycle_seq, spin_reversal, keep_programs,
            )

            samples[first:first + reads] = batch
            cycles.append(cycle)

            if keep_programs:
                programs.append(program)

        cycles_seconds = time.perf_counter() - start

        # --------------------------------------------------------------------
        # 4. Resolve chains and perform optional descent
        # --------------------------------------------------------------------

        start = time.perf_counter()

        processed = self.processor.process(
            problem, samples,
            chain_break_method=chain_break_method,
            postprocess=postprocess,
            keep_stages=keep_stages,
            keep_target=keep_target,
            output_vartype=output_vartype,
            seed=postprocess_seed,
        )

        postprocess_seconds = time.perf_counter() - start

        # --------------------------------------------------------------------
        # 5. Experiment diagnostics
        # --------------------------------------------------------------------

        factors = [cycle.scale_factor for cycle in cycles]

        timing = {
            "embedding_s": embedding_seconds,
            "programming_s": sum(c.programming_seconds for c in cycles),
            "sampling_s": sum(c.sampling_seconds for c in cycles),
            "cycles_s": cycles_seconds,
            "postprocessing_s": postprocess_seconds,
        }

        info = {
            "num_reads": num_reads,
            "reads_per_programming": reads_per_programming,
            "num_programming_cycles": len(cycles),

            "spin_reversal": spin_reversal,
            "chain_break_method": chain_break_method,
            "selected_stage": processed.selected,
            "output_vartype": output_vartype.name,

            "embedding": problem.footprint(self.hw),
            "embedding_search": search,

            "scale_min": min(factors),
            "scale_max": max(factors),

            "chain_breaks": processed.chain_breaks,
            "postprocess_runs": processed.reports,
            "postprocess_flips": processed.total_flips,

            "stages": processed.summary(),

            "rng": {
                "master_seed": self.seed,
                "explicit_seed": seed,
                "entropy": sequence.entropy,
                "spawn_key": list(sequence.spawn_key),
                "postprocess_seed": postprocess_seed,
            },

            "timing": timing,
        }

        if include_provenance:
            info["provenance"] = self.provenance()

        timing["total_s"] = time.perf_counter() - start_total

        return EmulationResult(
            problem=problem,
            processed=processed,
            cycles=cycles,
            programs=programs,
            info=info,
        )


# ============================================================================
# 5. Small standalone checks
# ============================================================================

if __name__ == "__main__":

    # ------------------------------------------------------------------------
    # Construct a small emulated device
    # ------------------------------------------------------------------------

    hw = Hardware.ideal_zephyr(m=2)
    schedule = Schedule.from_csv()

    config = ProgrammingConfig(
        dac_step_h=0.05,
        dac_step_j=0.025,
        ice_sigma_h=0.01,
        ice_sigma_j=0.01,
    )

    sampler = SAFreezeout(hw, schedule, freeze_s=0.6, num_sweeps=200)

    qpu = EmulatedQPU(
        hardware=hw,
        programming=config,
        sampler=sampler,
        seed=42,
    )

    print(hw.summary())
    print("Configuration hash:", qpu.config_hash())

    # ------------------------------------------------------------------------
    # Handmade logical problem and embedding
    # ------------------------------------------------------------------------

    logical = dimod.BinaryQuadraticModel.from_ising(
        {"x": -0.4, "y": 0.2},
        {("x", "y"): -0.5},
    )

    middle = next(q for q in hw.graph if hw.graph.degree[q] >= 2)
    left, right = list(hw.graph[middle])[:2]

    embedding = {
        "x": [left, middle],
        "y": [right],
    }

    problem = qpu.embed(logical, embedding, chain_strength=2.0)

    print("\nEmbedding:")
    print(problem.footprint(hw))

    assert problem.n_logical == 2
    assert problem.n_physical == 3

    # ------------------------------------------------------------------------
    # Standalone hardware programming
    # ------------------------------------------------------------------------

    program = qpu.program(problem, seed=7)

    print("\nIdeal fields:", program.ideal.h)
    print("Scaled fields:", program.scaled.h)
    print("Quantised fields:", program.quantised.h)
    print("Realized fields:", program.noisy.h)

    print("\nScale factor:", program.factor)
    print("Binding constraint:", program.binding)

    assert np.isclose(program.factor, 1.0)

    # ------------------------------------------------------------------------
    # Complete emulation with multiple programming cycles
    # ------------------------------------------------------------------------

    result = qpu.sample(
        problem,
        num_reads=120,
        reads_per_programming=50,
        postprocess="both",
        keep_stages=True,
        keep_target=True,
        keep_programs=True,
        output_vartype=dimod.SPIN,
        seed=123,
    )

    print("\nExperiment summary:")
    print(json.dumps(result.summary(), indent=2, default=_json_default))

    print("\nProgramming cycles:")

    for cycle in result.cycles:
        print(
            f"Cycle {cycle.index}: "
            f"{cycle.num_reads} reads, "
            f"scale={cycle.scale_factor:.4f}, "
            f"seed={cycle.sampler_seed}"
        )

    assert result.num_reads == 120
    assert result.num_cycles == 3

    assert [c.num_reads for c in result.cycles] == [50, 50, 20]
    assert len(result.programs) == 3
    assert len(result.stages) == 4

    assert result.cycle_for_read(0).index == 0
    assert result.cycle_for_read(50).index == 1
    assert result.cycle_for_read(119).index == 2

    # ------------------------------------------------------------------------
    # Reproducibility using an explicit experiment seed
    # ------------------------------------------------------------------------

    repeated = qpu.sample(
        problem,
        num_reads=120,
        reads_per_programming=50,
        output_vartype=dimod.SPIN,
        seed=123,
    )

    assert np.array_equal(
        result.raw_sampleset.record.sample,
        repeated.raw_sampleset.record.sample,
    )

    assert (
        [c.sampler_seed for c in result.cycles]
        == [c.sampler_seed for c in repeated.cycles]
    )

    print("\nReproducibility check passed")

    # ------------------------------------------------------------------------
    # Spin-reversal programming
    # ------------------------------------------------------------------------

    gauged = qpu.sample(
        problem,
        num_reads=100,
        reads_per_programming=20,
        spin_reversal=True,
        keep_programs=True,
        seed=123,
    )

    print("\nGauge-dependent scale factors:")
    print(gauged.scale_factors)

    for program in gauged.programs:
        assert program.gauge is not None
        assert np.all(program.corrected.J >= hw.j_range[0] - 1e-10)
        assert np.all(program.corrected.J <= hw.j_range[1] + 1e-10)

    # ------------------------------------------------------------------------
    # External physical Hamiltonian
    # ------------------------------------------------------------------------

    physical = dimod.BinaryQuadraticModel.from_ising(
        {left: -0.1, middle: -0.3, right: 0.2},
        {
            (left, middle): -2.0,
            (middle, right): -0.5,
        },
        offset=2.0,
    )

    external = qpu.embed(
        logical, embedding,
        physical_bqm=physical,
    )

    result = qpu.sample(external, num_reads=50, seed=42)

    print("\nExternally constructed physical problem:")
    print(result.sampleset.first)

    assert result.problem.builder == "external"
    assert result.num_reads == 50

    print("\nAll emulator checks passed.")