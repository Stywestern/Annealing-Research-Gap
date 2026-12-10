"""
Sampling of physical Ising Hamiltonians.

This module receives a realized physical Hamiltonian and returns physical
spin configurations. Hardware programming, embedding and postprocessing
are handled by their respective modules.

Available samplers:

    SAFreezeout     Classical sampling at an effective freeze-out temperature.
    SVMCSampler     Placeholder for spin-vector Monte Carlo.
    SQASampler      Placeholder for simulated quantum annealing.

All samplers follow the same interface:

    sampler = Sampler(hardware, schedule, ...)
    samples = sampler.sample(ar, num_reads, seed)

The returned array has shape (num_reads, num_qubits), contains spins
in {-1, +1}, and follows the variable ordering of ar.labels.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp

from dwave.samplers import SimulatedAnnealingSampler

if __package__:
    from .s1_hardware import Hardware, Schedule, IsingArrays
else:
    from s1_hardware import Hardware, Schedule, IsingArrays


# ============================================================================
# 1. Shared numerical utilities
# ============================================================================

def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")

    if value < 1:
        raise ValueError(f"{name} must be positive")

    return int(value)


def _colour_blocks(ar):
    """
    Group non-adjacent spins so they can be updated simultaneously.
    """

    graph = nx.Graph()
    graph.add_nodes_from(range(ar.n_qubits))
    graph.add_edges_from(zip(ar.rows, ar.cols))

    colours = nx.greedy_color(graph, strategy="largest_first")

    blocks = {}

    for spin, colour in colours.items():
        blocks.setdefault(colour, []).append(spin)

    return [np.asarray(block, dtype=int) for block in blocks.values()]


def _coupling_matrix(ar):
    """Construct a symmetric sparse interaction matrix."""

    n = ar.n_qubits

    rows = np.concatenate([ar.rows, ar.cols])
    cols = np.concatenate([ar.cols, ar.rows])
    values = np.concatenate([ar.J, ar.J])

    return sp.csr_matrix((values, (rows, cols)), shape=(n, n), dtype=np.float32)


# ============================================================================
# 2. Classical freeze-out sampler
# ============================================================================

class SAFreezeout:
    """
    Approximate the output of an annealer using classical sampling at
    an effective freeze-out temperature.

    The hardware provides the physical temperature and its conversion
    into inverse Ising energy units.

    The sampler determines the freeze-out fraction s* and obtains:

        beta_final = hardware.beta(B(s*))

    The freeze-out fraction is an experimental assumption.

    Sampling methods:

        anneal    Classical simulated annealing.
        pt        Parallel tempering.

    All reads in one sample() call use the same temperature parameters.
    """

    def __init__(self, hardware: Hardware, schedule: Schedule, freeze_s=0.6,
                 num_sweeps=1000, beta_hot=0.1, method="anneal",
                 pt_replicas=24, pt_swap_every=1):

        if method not in ("anneal", "pt"):
            raise ValueError("method must be 'anneal' or 'pt'")

        if not np.isfinite(freeze_s) or not 0 <= freeze_s <= 1:
            raise ValueError("freeze_s must be a fraction between 0 and 1")

        if not np.isfinite(beta_hot) or beta_hot <= 0:
            raise ValueError("beta_hot must be positive and finite")

        self.hw = hardware
        self.schedule = schedule

        # Freeze-out and classical sampling parameters.
        self.freeze_s = float(freeze_s)
        self.beta_hot = float(beta_hot)
        self.num_sweeps = _positive_integer(num_sweeps, "num_sweeps")
        self.method = method

        # Parallel tempering parameters.
        self.pt_replicas = _positive_integer(pt_replicas, "pt_replicas")
        self.pt_swap_every = _positive_integer(pt_swap_every, "pt_swap_every")

        if self.pt_replicas < 2:
            raise ValueError("Parallel tempering requires at least two replicas")

        self.last_info = {}

    # ------------------------------------------------------------------------
    # Freeze-out temperature
    # ------------------------------------------------------------------------

    def beta_final(self):
        """Effective inverse temperature at the assumed freeze-out point."""

        _, B = self.schedule.at(self.freeze_s)

        beta = self.hw.beta(B)

        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("The selected freeze-out point gives an invalid inverse temperature")

        return float(beta)

    def beta_range(self):
        """Classical annealing range from high to low temperature."""

        cold = self.beta_final()
        hot = min(self.beta_hot, cold / 10.0)

        return hot, cold

    # ------------------------------------------------------------------------
    # Public sampling interface
    # ------------------------------------------------------------------------

    def sample(self, ar: IsingArrays, num_reads: int, seed: int) -> np.ndarray:
        """
        Sample one realized physical Ising Hamiltonian.

        Parameters
        ----------
        ar : IsingArrays
            Physical fields and couplings after hardware programming.

        num_reads : int
            Number of requested spin configurations.

        seed : int
            Random seed supplied by the emulator.

        Returns
        -------
        np.ndarray
            Physical spins ordered according to ar.labels.
        """

        num_reads = _positive_integer(num_reads, "num_reads")

        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise TypeError("Sampler seed must be an integer")

        if not 0 <= seed < 2**31:
            raise ValueError("Sampler seed must lie in [0, 2**31)")

        if ar.n_qubits == 0:
            raise ValueError("Cannot sample an empty Ising problem")

        seed = int(seed)

        # Temperature is always derived from the hardware and schedule.
        hot, cold = self.beta_range()

        # Sample the supplied Hamiltonian.
        if self.method == "anneal":
            spins, details = self._sample_anneal(ar, num_reads, seed, hot, cold)

        else:
            spins, details = self._sample_pt(ar, num_reads, seed, hot, cold)

        if spins.shape != (num_reads, ar.n_qubits):
            raise RuntimeError("Sampler returned an unexpected sample shape")

        # Energies refer to the Hamiltonian actually sampled.
        energy = ar.energies(spins)

        _, B = self.schedule.at(self.freeze_s)

        self.last_info = {
            "method": self.method,
            "seed": seed,
            "num_reads": num_reads,
            "num_sweeps": self.num_sweeps,
            "n_spins": ar.n_qubits,

            "temperature_mk": self.hw.temperature_mk,
            "freeze_s_used": self.freeze_s,
            "B_ghz": B,

            "beta_hot_used": hot,
            "beta_used": cold,
            "kT_scaled": 1.0 / cold,

            "mean_energy": float(energy.mean()),
            "min_energy": float(energy.min()),
            "std_energy": float(energy.std()),

            **details,
        }

        return spins

    # ------------------------------------------------------------------------
    # Simulated annealing
    # ------------------------------------------------------------------------

    def _sample_anneal(self, ar, num_reads, seed, hot, cold):
        """Classical simulated annealing using Ocean."""

        sampler = SimulatedAnnealingSampler()

        result = sampler.sample(
            ar.to_bqm(),
            num_reads=num_reads,
            num_sweeps=self.num_sweeps,
            beta_range=(hot, cold),
            beta_schedule_type="geometric",
            seed=seed,
        )

        # Ocean may return variables in a different order.
        positions = {v: i for i, v in enumerate(result.variables)}
        columns = [positions[v] for v in ar.labels]

        spins = result.record.sample[:, columns].astype(np.int8)

        details = {"beta_schedule_type": "geometric"}

        return spins, details

    # ------------------------------------------------------------------------
    # Parallel tempering
    # ------------------------------------------------------------------------

    def _sample_pt(self, ar, num_reads, seed, hot, cold):
        """
        Independent parallel tempering simulations.

        Each read contains several replicas at different temperatures.
        Neighboring replicas periodically exchange their configurations.

        Only the coldest replica is returned from each simulation.
        """

        rng = np.random.default_rng(seed)

        n = ar.n_qubits
        K = self.pt_replicas
        R = num_reads

        # Temperature ladder from hot to cold.
        betas = np.geomspace(hot, cold, K)
        beta3 = betas.astype(np.float32)[None, :, None]

        # Physical interactions and independent update blocks.
        J = _coupling_matrix(ar)
        h = ar.h.astype(np.float32)

        blocks = _colour_blocks(ar)

        J_blocks = [J[block] for block in blocks]
        h_blocks = [h[block, None, None] for block in blocks]

        # Dimensions: physical spin, replica, independent read.
        spins = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float32),
            size=(n, K, R),
        )

        swap_accepts = np.zeros(K - 1)
        swap_attempts = np.zeros(K - 1)

        exchange_round = 0

        for sweep in range(self.num_sweeps):

            # Local Metropolis updates.
            for block, Jb, hb in zip(blocks, J_blocks, h_blocks):

                local = (Jb @ spins.reshape(n, K * R)).reshape(len(block), K, R)
                local += hb

                current = spins[block]

                delta = -2.0 * current * local

                probability = np.exp(-np.maximum(beta3 * delta, 0.0))
                accept = rng.random(delta.shape, dtype=np.float32) < probability

                spins[block] = np.where(accept, -current, current)

            if (sweep + 1) % self.pt_swap_every:
                continue

            # Calculate the energy of each replica.
            fields = (J @ spins.reshape(n, K * R)).reshape(n, K, R)

            linear = (h[:, None, None] * spins).sum(axis=0, dtype=np.float64)
            quadratic = 0.5 * (spins * fields).sum(axis=0, dtype=np.float64)

            energy = linear + quadratic

            # Alternate between even and odd neighboring replica pairs.
            parity = 0 if K == 2 else exchange_round % 2
            pairs = np.arange(parity, K - 1, 2)

            exchange_round += 1

            if not pairs.size:
                continue

            # Replica exchange acceptance probability.
            dbeta = (betas[pairs + 1] - betas[pairs])[:, None]
            denergy = energy[pairs + 1] - energy[pairs]

            probability = np.exp(np.minimum(dbeta * denergy, 0.0))
            accept = rng.random(probability.shape) < probability

            # Exchange accepted configurations.
            first = spins[:, pairs, :]
            second = spins[:, pairs + 1, :]

            mask = accept[None, :, :]

            spins[:, pairs, :] = np.where(mask, second, first)
            spins[:, pairs + 1, :] = np.where(mask, first, second)

            swap_accepts[pairs] += accept.sum(axis=1)
            swap_attempts[pairs] += R

        # Collect the coldest replicas.
        samples = spins[:, -1, :].T.astype(np.int8)

        rates = np.divide(
            swap_accepts, swap_attempts,
            out=np.zeros_like(swap_accepts),
            where=swap_attempts > 0,
        )

        details = {
            "pt_replicas": K,
            "pt_beta_ladder": betas.tolist(),
            "pt_swap_acceptance": rates.tolist(),
            "pt_swap_attempts": swap_attempts.astype(int).tolist(),
        }

        return samples, details

    # ------------------------------------------------------------------------
    # Thermal diagnostics
    # ------------------------------------------------------------------------

    def thermal_resolution(self, ar):
        """
        Compare programmed coefficient magnitudes with the thermal energy
        at the assumed freeze-out point.

        These are coefficient-level diagnostics. The energy cost of an
        actual spin transition also depends on neighboring spin values.
        """

        beta = self.beta_final()
        kT = 1.0 / beta

        def statistics(values):
            values = np.abs(values[values != 0])

            if not values.size:
                return {
                    "nonzero": 0,
                    "min_abs": None,
                    "median_abs": None,
                    "max_abs": None,
                    "below_kT_pct": None,
                }

            return {
                "nonzero": int(values.size),
                "min_abs": float(values.min()),
                "median_abs": float(np.median(values)),
                "max_abs": float(values.max()),
                "below_kT_pct": float(100.0 * np.mean(values < kT)),
            }

        h = statistics(ar.h)
        J = statistics(ar.J)

        return {
            "beta": beta,
            "kT_scaled": kT,

            **{f"h_{key}": value for key, value in h.items()},
            **{f"J_{key}": value for key, value in J.items()},

            "kT_over_max_abs_J": kT / J["max_abs"] if J["nonzero"] else None,
        }

    # ------------------------------------------------------------------------
    # Sampler configuration
    # ------------------------------------------------------------------------

    def describe(self):
        """Describe the sampler independently of previous sampling calls."""

        hot, cold = self.beta_range()

        config = {
            "class": type(self).__name__,
            "method": self.method,

            "temperature_mk": self.hw.temperature_mk,
            "freeze_s": self.freeze_s,

            "beta_hot": self.beta_hot,
            "beta_hot_used": hot,
            "beta_final": cold,

            "num_sweeps": self.num_sweeps,
        }

        if self.method == "pt":
            config["pt_replicas"] = self.pt_replicas
            config["pt_swap_every"] = self.pt_swap_every

        return config


# ============================================================================
# 3. Spin-vector Monte Carlo
# ============================================================================

class SVMCSampler:
    """
    Future implementation of a semiclassical spin-vector annealing model.

    Intended responsibilities:

        - Represent physical spins using continuous angular variables.
        - Follow the hardware annealing schedule A(s) and B(s).
        - Use the hardware temperature in the transition probabilities.
        - Project the final spin orientations onto classical Ising states.
    """

    def __init__(self, hardware: Hardware, schedule: Schedule):
        self.hw = hardware
        self.schedule = schedule

    def sample(self, ar: IsingArrays, num_reads: int, seed: int) -> np.ndarray:
        raise NotImplementedError("Spin-vector Monte Carlo has not been implemented")


# ============================================================================
# 4. Simulated quantum annealing
# ============================================================================

class SQASampler:
    """
    Future implementation of simulated quantum annealing.

    Intended responsibilities:

        - Represent the transverse-field Ising Hamiltonian.
        - Construct the corresponding imaginary-time spin system.
        - Follow the hardware annealing schedule A(s) and B(s).
        - Apply temperature-dependent Monte Carlo updates.
        - Extract classical physical spin configurations.
    """

    def __init__(self, hardware: Hardware, schedule: Schedule):
        self.hw = hardware
        self.schedule = schedule

    def sample(self, ar: IsingArrays, num_reads: int, seed: int) -> np.ndarray:
        raise NotImplementedError("Simulated quantum annealing has not been implemented")


# ============================================================================
# 5. Sampler construction
# ============================================================================

SAMPLERS = {
    "sa": SAFreezeout,
    "svmc": SVMCSampler,
    "sqa": SQASampler,
}


def make_sampler(kind, hardware, schedule, **kwargs):
    """Construct a sampler using the supplied hardware and schedule."""

    if kind not in SAMPLERS:
        raise ValueError(f"Unknown sampler {kind!r}. Available samplers: {list(SAMPLERS)}")

    sampler = SAMPLERS[kind]

    return sampler(hardware, schedule, **kwargs)


# ============================================================================
# 6. Small standalone checks
# ============================================================================

if __name__ == "__main__":

    hw = Hardware.ideal_zephyr(m=2)

    # Handmade schedule for testing the temperature calculation.
    schedule = Schedule(
        s=[0.0, 0.5, 1.0],
        A=[10.0, 4.0, 0.0],
        B=[0.0, 4.0, 12.0],
    )

    # Two-spin ferromagnetic Ising problem.
    ar = IsingArrays(
        labels=[17, 3],
        h=[-0.5, 0.2],
        rows=[0],
        cols=[1],
        J=[-1.0],
    )

    sampler = make_sampler("sa", hw, schedule, freeze_s=0.5, num_sweeps=200)

    # ------------------------------------------------------------------------
    # Hardware temperature and freeze-out
    # ------------------------------------------------------------------------

    beta = sampler.beta_final()

    print("Hardware temperature:", hw.temperature_mk, "mK")
    print("Freeze-out fraction:", sampler.freeze_s)
    print("Effective inverse temperature:", beta)
    print("Thermal energy:", 1.0 / beta)

    assert np.isclose(beta, hw.beta(4.0))

    # ------------------------------------------------------------------------
    # Sampling and reproducibility
    # ------------------------------------------------------------------------

    samples = sampler.sample(ar, num_reads=100, seed=42)
    repeated = sampler.sample(ar, num_reads=100, seed=42)

    assert samples.shape == (100, 2)
    assert samples.dtype == np.int8
    assert np.all(np.isin(samples, (-1, 1)))
    assert np.array_equal(samples, repeated)

    print("\nFirst five samples:")
    print(samples[:5])

    # ------------------------------------------------------------------------
    # Exact energies of the four possible states
    # ------------------------------------------------------------------------

    states = np.array([
        [-1, -1],
        [-1,  1],
        [ 1, -1],
        [ 1,  1],
    ])

    exact = ar.energies(states)
    sampled = ar.energies(samples)

    print("\nState energies and observed frequencies:")

    for state, energy in zip(states, exact):
        count = np.count_nonzero(np.all(samples == state, axis=1))

        print(f"{state}    E={energy:6.2f}    reads={count}")

    assert np.isclose(exact.min(), -1.3)
    assert sampled.min() >= exact.min() - 1e-10

    assert np.isclose(sampler.last_info["min_energy"], sampled.min())
    assert np.isclose(sampler.last_info["mean_energy"], sampled.mean())

    # ------------------------------------------------------------------------
    # Reducing the problem scale must not change the sampler temperature
    # ------------------------------------------------------------------------

    weak = ar.with_values(h=0.1 * ar.h, J=0.1 * ar.J)

    weak_samples = sampler.sample(weak, num_reads=100, seed=42)

    assert np.isclose(sampler.last_info["beta_used"], beta)

    print("\nThermal resolution of the original problem:")
    print(sampler.thermal_resolution(ar))

    print("\nThermal resolution of the weakened problem:")
    print(sampler.thermal_resolution(weak))

    # ------------------------------------------------------------------------
    # Parallel tempering
    # ------------------------------------------------------------------------

    pt = SAFreezeout(
        hw, schedule, freeze_s=0.5,
        method="pt", pt_replicas=6, num_sweeps=50,
    )

    samples = pt.sample(ar, num_reads=20, seed=42)

    assert samples.shape == (20, 2)
    assert np.all(np.isin(samples, (-1, 1)))
    assert np.isclose(pt.beta_final(), beta)

    print("\nParallel tempering swap acceptance:")
    print(pt.last_info["pt_swap_acceptance"])

    print("\nAll sampler checks passed.")