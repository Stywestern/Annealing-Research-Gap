"""
r2_objectives.py

Mathematical properties of physical Ising representations.

Research Question A
-------------------
Which measurable properties of an embedding and its coefficient
allocation predict the preservation of the logical energy landscape
and the quality of sampled solutions?

Metric groups
-------------
R : Range and hardware utilization
Q : Coefficient resolution
L : Logical energy landscape distortion
C : Chain loads and stability

This module does not perform embedding search, sampling,
solution decoding or statistical evaluation.

Run directly from the project root:

    python -m solvers.range_embedding.r2_objectives
"""

from __future__ import annotations

from itertools import combinations

import dimod
import numpy as np

from solvers.simulated_quantum_annealing.s1_hardware import (
    Hardware, Programmer, ProgrammingConfig, ProgrammedProblem, dynamic_range,
)
from solvers.simulated_quantum_annealing.s2_embedding import EmbeddedProblem
from solvers.range_embedding.r1_model import PhysicalModel, reconstruct


# ============================================================================
# 1. Common numerical functions
# ============================================================================

def max_abs(values):
    """Largest absolute coefficient, or zero for an empty array."""
    values = np.asarray(values, dtype=float)

    if not values.size:
        return 0.0

    return float(np.max(np.abs(values)))


def safe_ratio(numerator, denominator):
    """
    Nonnegative ratio with explicit zero-denominator handling.

    0 / 0 -> 0
    x / 0 -> infinity, for x > 0
    """
    if denominator == 0:
        return 0.0 if numerator == 0 else np.inf

    return float(numerator / denominator)


def hardware_ratios(hardware: Hardware):
    """
    Express field and chain capacities in problem-coupler units.

    rho   = symmetric field capacity / symmetric coupling capacity
    kappa = negative coupling capacity / symmetric coupling capacity

    The symmetric capacities provide a common reference for comparing
    coefficient classes. Actual hardware scaling is calculated separately
    through Programmer.scaling_factor().
    """
    h_capacity = min(map(abs, hardware.h_range))
    j_capacity = min(map(abs, hardware.j_range))
    f_capacity = abs(hardware.j_range[0])
    rho = h_capacity / j_capacity
    kappa = f_capacity / j_capacity
    return rho, kappa


# ============================================================================
# 2. Range metrics
# ============================================================================

def problem_peak(problem: EmbeddedProblem, hardware: Hardware):
    """
    R1: Maximum normalized problem coefficient.

    Excludes internal chain couplers.
    """
    rho, _ = hardware_ratios(hardware)
    ar = problem.ideal
    return max(max_abs(ar.h) / rho, max_abs(ar.J[~problem.is_chain]))


def physical_peak(problem: EmbeddedProblem, hardware: Hardware):
    """
    R2: Maximum normalized physical coefficient.

    Includes internal chain couplers.
    """
    rho, kappa = hardware_ratios(hardware)
    ar = problem.ideal
    return max(
        max_abs(ar.h) / rho,
        max_abs(ar.J[~problem.is_chain]),
        max_abs(ar.J[problem.is_chain]) / kappa,
    )


def hardware_scale(problem: EmbeddedProblem, hardware: Hardware):
    """
    R3: Actual hardware scaling factor in the original spin frame.

    Accounts for asymmetric field and coupler limits and signed
    per-group coupling constraints.

    Larger is better.
    """
    programmer = Programmer(hardware)
    factor, _, _ = programmer.scaling_factor(problem.ideal)
    return factor


def range_metrics(problem: EmbeddedProblem, hardware: Hardware):
    """
    Summarize the coefficient range before programming.

    Problem terms and internal chain interactions are also
    reported separately.
    """
    ar = problem.ideal
    h = ar.h
    J = ar.J[~problem.is_chain]
    F = ar.J[problem.is_chain]

    rho, kappa = hardware_ratios(hardware)
    normalized_problem = np.concatenate((h / rho, J))
    normalized_physical = np.concatenate((h / rho, J, F / kappa))

    programmer = Programmer(hardware)
    factor, binding, limits = programmer.scaling_factor(ar)

    return {
        "rho": rho,
        "kappa": kappa,
        "max_h": max_abs(h),
        "max_J": max_abs(J),
        "max_F": max_abs(F),
        "peak_problem": max_abs(normalized_problem),
        "peak_physical": max_abs(normalized_physical),
        "range_h": dynamic_range(h),
        "range_J": dynamic_range(J),
        "range_F": dynamic_range(F),
        "range_problem_raw": dynamic_range(np.concatenate((h, J))),
        "range_physical_raw": dynamic_range(np.concatenate((h, J, F))),
        "range_problem_normalized": dynamic_range(normalized_problem),
        "range_physical_normalized": dynamic_range(normalized_physical),
        "scale_factor": factor,
        "binding_constraint": binding,
        "scale_limit_h": limits["h"],
        "scale_limit_J": limits["J"],
        "scale_limit_group": limits["per_group"],
    }


# ============================================================================
# 3. Coefficient resolution
# ============================================================================

def coefficient_resolution(reference, actual):
    """
    Compare coefficients before and after finite-resolution programming.

    Both arrays must be expressed in the same units.

    Exact zero is intentional. A nonzero DAC code represents
    a surviving coefficient regardless of its magnitude.
    """
    reference = np.asarray(reference, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if reference.shape != actual.shape:
        raise ValueError("Coefficient arrays must have identical shapes")

    active = reference != 0
    erased = active & (actual == 0)
    n_active = int(np.count_nonzero(active))
    n_erased = int(np.count_nonzero(erased))

    magnitude = np.abs(reference)
    total_magnitude = float(magnitude.sum())
    erased_magnitude = float(magnitude[erased].sum())

    error = actual - reference

    return {
        "active": n_active,
        "erased": n_erased,
        "surviving": n_active - n_erased,
        "erased_fraction": safe_ratio(n_erased, n_active),
        "erased_magnitude_fraction": safe_ratio(erased_magnitude, total_magnitude),
        "mae": float(np.mean(np.abs(error))) if error.size else 0.0,
        "rmse": float(np.sqrt(np.mean(error ** 2))) if error.size else 0.0,
        "max_error": max_abs(error),
    }


def resolution_metrics(problem: EmbeddedProblem, cycle: ProgrammedProblem, stage="corrected"):
    """
    Q1/Q2: Physical coefficient survival and programming errors.

    quantised : DAC rounding only
    corrected : DAC rounding and aggregate group correction

    Control noise is excluded because a noisy zero coefficient
    would no longer be distinguishable through an exact-zero test.
    """
    if cycle.ideal is not problem.ideal:
        raise ValueError("The programming cycle belongs to a different candidate")

    if stage not in ("quantised", "corrected"):
        raise ValueError("Resolution stage must be 'quantised' or 'corrected'")

    reference = cycle.scaled
    actual = getattr(cycle, stage)

    external = ~problem.is_chain
    internal = problem.is_chain

    return {
        "h": coefficient_resolution(reference.h, actual.h),
        "J": coefficient_resolution(reference.J[external], actual.J[external]),
        "F": coefficient_resolution(reference.J[internal], actual.J[internal]),
        "problem": coefficient_resolution(
            np.concatenate((reference.h, reference.J[external])),
            np.concatenate((actual.h, actual.J[external])),
        ),
        "physical": coefficient_resolution(
            np.concatenate((reference.h, reference.J)),
            np.concatenate((actual.h, actual.J)),
        ),
    }


# ============================================================================
# 4. Logical coefficient representation
# ============================================================================

def logical_vectors(reference, actual):
    """
    Convert two logical SPIN BQMs into aligned coefficient vectors.

    The ordering is:

        [h_0, ..., h_n, J_01, J_02, ...]

    The vectors include the union of both interaction sets.

    Constant offsets are excluded because they do not affect
    relative energies or the ordering of logical configurations.
    """
    if (reference.vartype is not dimod.SPIN or actual.vartype is not dimod.SPIN):
        raise ValueError("Both logical models must use SPIN variables")

    variables = list(reference.variables)

    if set(variables) != set(actual.variables):
        raise ValueError("Logical models must have identical variable sets")

    index = {v: i for i, v in enumerate(variables)}
    edges = {}

    for bqm in (reference, actual):
        for u, v, _ in bqm.iter_quadratic():
            if index[u] > index[v]:
                u, v = v, u
            edges[u, v] = None

    ref_h = np.array([reference.get_linear(v) for v in variables], dtype=float)
    act_h = np.array([actual.get_linear(v) for v in variables], dtype=float)
    ref_J = np.array([reference.get_quadratic(u, v, default=0.0) for u, v in edges], dtype=float)
    act_J = np.array([actual.get_quadratic(u, v, default=0.0) for u, v in edges], dtype=float)

    theta = np.concatenate((ref_h, ref_J))
    theta_hat = np.concatenate((act_h, act_J))
    return theta, theta_hat


# ============================================================================
# 5. Landscape preservation
# ============================================================================

def normalized_error(reference, actual):
    """
    L1: Relative Euclidean coefficient error.

    Equivalent to the normalized RMS energy error over all
    uniformly distributed logical spin configurations, after
    removing constant offsets.

    Smaller is better.
    """
    reference = np.asarray(reference, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if reference.shape != actual.shape:
        raise ValueError("Coefficient arrays must have identical shapes")

    return safe_ratio(np.linalg.norm(actual - reference), np.linalg.norm(reference))


def relative_error(reference, actual):
    """
    L2: Mean absolute relative coefficient error.

    Each originally nonzero coefficient receives equal importance.

    A coefficient erased by programming contributes an error of 1.
    """
    reference = np.asarray(reference, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if reference.shape != actual.shape:
        raise ValueError("Coefficient arrays must have identical shapes")

    active = reference != 0

    if not np.any(active):
        return 0.0 if not np.any(actual) else np.inf

    return float(np.mean(np.abs(actual[active] - reference[active]) / np.abs(reference[active])))


def landscape_correlation(reference, actual):
    """
    Exact Pearson correlation of the two energy landscapes
    under uniformly distributed logical spin configurations.

    Calculated directly from their coefficient vectors.

    Returns NaN if either Hamiltonian is constant.
    """
    reference = np.asarray(reference, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if reference.shape != actual.shape:
        raise ValueError("Coefficient arrays must have identical shapes")

    denominator = np.linalg.norm(reference) * np.linalg.norm(actual)

    if denominator == 0:
        return np.nan

    correlation = np.dot(reference, actual) / denominator
    return float(np.clip(correlation, -1.0, 1.0))


def shape_loss(reference, actual):
    """
    L3: Scale-invariant landscape distortion.

    0 : identical shape under positive scaling
    1 : orthogonal coefficient vectors
    2 : completely reversed energy landscape

    A completely erased nonconstant model receives loss 1.
    """
    correlation = landscape_correlation(reference, actual)

    if np.isnan(correlation):
        if not np.any(reference) and not np.any(actual):
            return 0.0

        return 1.0

    return 1.0 - correlation


def energy_error_bound(reference, actual):
    """
    L4: Upper bound on absolute energy distortion for any state.

    Constant offsets are excluded.
    """
    reference = np.asarray(reference, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if reference.shape != actual.shape:
        raise ValueError("Coefficient arrays must have identical shapes")

    return float(np.sum(np.abs(actual - reference)))


def landscape_metrics(problem: EmbeddedProblem, cycle: ProgrammedProblem, stage="corrected"):
    """
    Compare the original and reconstructed logical Hamiltonians.

    The effective Hamiltonian is restored to the original units
    before calculating absolute and relative errors.

    The programmed energy scale is reported separately.
    """
    effective = reconstruct(problem, cycle, stage=stage, original_units=True)
    theta, theta_hat = logical_vectors(problem.logical, effective)
    n = len(problem.logical.variables)
    error = theta_hat - theta
    active = theta != 0
    erased = active & (theta_hat == 0)
    reversed_sign = active & (theta * theta_hat < 0)

    return {
        "stage": stage,
        "scale_factor": 1.0 if stage in ("ideal", "target") else cycle.factor,
        "logical_coefficients": int(np.count_nonzero(active)),
        "logical_erased": int(np.count_nonzero(erased)),
        "logical_sign_reversals": int(np.count_nonzero(reversed_sign)),
        "normalized_error": normalized_error(theta, theta_hat),
        "relative_error": relative_error(theta, theta_hat),
        "shape_loss": shape_loss(theta, theta_hat),
        "energy_error_bound": energy_error_bound(theta, theta_hat),
        "landscape_correlation": landscape_correlation(theta, theta_hat),
        "energy_error_rms": float(np.linalg.norm(error)),
        "normalized_error_h": normalized_error(theta[:n], theta_hat[:n]),
        "normalized_error_J": normalized_error(theta[n:], theta_hat[n:]),
        "relative_error_h": relative_error(theta[:n], theta_hat[:n]),
        "relative_error_J": relative_error(theta[n:], theta_hat[n:]),
    }


# ============================================================================
# 6. Chain loads
# ============================================================================

def qubit_loads(problem: EmbeddedProblem):
    """
    Calculate external load and internal ferromagnetic support.

    External load:

        w_q = |h_q| + sum |J_external|

    Internal support:

        b_q = sum |J_chain|

    Array positions follow problem.ideal.labels.
    """
    ar = problem.ideal

    external = ~problem.is_chain
    internal = problem.is_chain
    load = np.abs(ar.h).copy()
    support = np.zeros_like(ar.h)
    np.add.at(load, ar.rows[external], np.abs(ar.J[external]))
    np.add.at(load, ar.cols[external], np.abs(ar.J[external]))
    np.add.at(support, ar.rows[internal], np.abs(ar.J[internal]))
    np.add.at(support, ar.cols[internal], np.abs(ar.J[internal]))
    return load, support


def chain_metrics(problem: EmbeddedProblem):
    """
    C1/C2: Inexpensive local indicators of chain stability.

    Single-qubit variables are excluded from support ratios.
    """
    load, support = qubit_loads(problem)
    lengths = np.bincount(problem.owner, minlength=len(problem.variables))
    chained = lengths[problem.owner] > 1

    ratios = np.zeros_like(load)
    valid = chained & (support > 0)
    ratios[valid] = load[valid] / support[valid]
    ratios[chained & (support == 0) & (load > 0)] = np.inf

    return {
        "max_load": max_abs(load),
        "mean_load": float(load.mean()) if load.size else 0.0,
        "max_support": max_abs(support),
        "max_load_ratio": max_abs(ratios[chained]),
        "mean_load_ratio": float(ratios[chained].mean()) if np.any(chained) else 0.0,
        "qubits_overloaded": int(np.count_nonzero(ratios[chained] > 1.0)),
        "n_chained_qubits": int(np.count_nonzero(chained)),
        "max_chain_length": int(lengths.max()) if lengths.size else 0,
        "mean_chain_length": float(lengths.mean()) if lengths.size else 0.0,
    }


# ============================================================================
# 7. Chain cut stability
# ============================================================================

def coefficient_quantiles(values):
    """Magnitude quantiles of active terms. An empty class has no quantiles."""
    magnitudes = np.abs(np.asarray(values, dtype=float))
    active = magnitudes[magnitudes > 0]
    levels = [1, 5, 25, 50, 75, 95, 99]
    quantiles = np.percentile(active, levels) if active.size else [None] * len(levels)
    return {f"p{p:02d}": None if q is None else float(q) for p, q in zip(levels, quantiles)}


def chain_cut_ratios(problem: EmbeddedProblem, max_chain_length=16, *, unit_bonds=False):
    """
    C3: Conservative stability analysis for every chain cut.

    For a chain partitioned into S and T:

        ratio = min(load(S), load(T)) / bond_capacity(S,T)

    Each undirected cut is considered once. With unit_bonds=True, return the
    absolute threshold for uniform bonds per chain. Strictly exceed this
    threshold to certify integrity. Zero means there is no external load
    on at least one side of every cut.

    A maximum ratio strictly below one is sufficient to exclude
    broken-chain ground states of the ideal physical model.

    The condition is conservative and does not predict the
    probability of chain breaks during sampling.

    Complexity is exponential in individual chain length.
    """
    ar = problem.ideal
    load, _ = qubit_loads(problem)
    n = len(problem.variables)

    positions = [[] for _ in range(n)]
    bonds = [[] for _ in range(n)]

    for q, owner in enumerate(problem.owner):
        positions[owner].append(q)

    for k in np.flatnonzero(problem.is_chain):
        q = int(ar.rows[k])
        r = int(ar.cols[k])
        owner = int(problem.owner[q])
        if ar.J[k] != 0:
            bonds[owner].append((q, r, 1. if unit_bonds else abs(float(ar.J[k]))))

    results = {}

    for i, variable in enumerate(problem.variables):
        chain = positions[i]

        if len(chain) <= 1:
            results[variable] = 0.0
            continue

        if len(chain) > max_chain_length:
            raise ValueError(
                f"Chain {variable!r} has length {len(chain)}. "
                f"Exact cut enumeration is limited to "
                f"{max_chain_length} qubits."
            )
        worst = 0.0

        # Fix the first qubit on the complementary side.
        # This avoids evaluating both S and its complement.
        remaining = chain[1:]

        for size in range(1, len(remaining) + 1):
            for subset in combinations(remaining, size):
                side = set(subset)
                left_load = sum(load[q] for q in side)
                right_load = sum(load[q] for q in chain if q not in side)

                capacity = sum(strength for q, r, strength in bonds[i] if (q in side) != (r in side))

                ratio = safe_ratio(min(left_load, right_load), capacity)
                worst = max(worst, ratio)
        results[variable] = worst

    return results


def cut_metrics(problem: EmbeddedProblem, max_chain_length=16):
    """Summarize the conservative chain cut analysis."""
    ratios = chain_cut_ratios(problem, max_chain_length=max_chain_length)
    chained = {v: ratio for v, ratio in ratios.items() if len(problem.embedding[v]) > 1}

    values = np.asarray(list(chained.values()), dtype=float)
    worst_variable = max(chained, key=chained.get) if chained else None

    return {
        "max_cut_ratio": max_abs(values),
        "mean_cut_ratio": float(values.mean()) if values.size else 0.0,
        "n_uncertified_chains": int(np.count_nonzero(values >= 1.0)),
        "worst_chain": worst_variable,
        "ground_state_integrity_certified": bool(np.all(values < 1.0)),
        "per_chain": ratios,
    }


# ============================================================================
# 8. Combined mathematical evaluation
# ============================================================================

def evaluate(
    problem: EmbeddedProblem, hardware: Hardware, cycle: ProgrammedProblem | None = None,
    *, include_cuts=False, include_noise=False, max_chain_length=16,
):
    """
    Calculate candidate properties without running a sampler.

    A programming cycle is optional.

    Expensive chain-cut enumeration is disabled by default.
    """
    results = {"range": range_metrics(problem, hardware), "chains": chain_metrics(problem)}

    if include_cuts:
        results["cuts"] = cut_metrics(problem, max_chain_length=max_chain_length)

    if cycle is not None:
        results["resolution"] = resolution_metrics(problem, cycle, stage="corrected")
        results["landscape"] = landscape_metrics(problem, cycle, stage="corrected")

        if include_noise:
            results["landscape_noisy"] = landscape_metrics(problem, cycle, stage="noisy")

    return results


# ============================================================================
# 9. Module checks
# ============================================================================

if __name__ == "__main__":
    from itertools import product
    import json

    # ------------------------------------------------------------------------
    # Basic numerical identities
    # ------------------------------------------------------------------------
    print("\n1. Numerical identities")

    theta = np.array([1.0, -2.0, 3.0, -4.0])

    assert np.isclose(normalized_error(theta, theta), 0.0)
    assert np.isclose(relative_error(theta, theta), 0.0)
    assert np.isclose(shape_loss(theta, theta), 0.0)
    assert np.isclose(landscape_correlation(theta, theta), 1.0)
    assert np.isclose(landscape_correlation(theta, -theta), -1.0)
    assert np.isclose(shape_loss(theta, -theta), 2.0)

    print("Identity and sign reversal checks passed")

    # ------------------------------------------------------------------------
    # Positive rescaling
    # ------------------------------------------------------------------------
    print("\n2. Positive rescaling")

    scaled = 0.25 * theta

    assert np.isclose(normalized_error(theta, scaled), 0.75)
    assert np.isclose(relative_error(theta, scaled), 0.75)
    assert np.isclose(shape_loss(theta, scaled), 0.0)

    print("Normalized error:", normalized_error(theta, scaled))
    print("Shape loss:", shape_loss(theta, scaled))

    # ------------------------------------------------------------------------
    # Coefficient erasure
    # ------------------------------------------------------------------------
    print("\n3. Coefficient erasure")

    reference = np.array([1.0, 2.0, 3.0, 4.0, 0.0])
    actual = np.array([0.0, 2.0, 0.0, 4.0, 0.0])
    resolution = coefficient_resolution(reference, actual)

    assert resolution["active"] == 4
    assert resolution["erased"] == 2
    assert np.isclose(resolution["erased_fraction"], 0.5)
    assert np.isclose(resolution["erased_magnitude_fraction"], 0.4)

    print(json.dumps(resolution, indent=2))

    # ------------------------------------------------------------------------
    # Logical vector alignment
    # ------------------------------------------------------------------------
    print("\n4. Logical vector alignment")

    first = dimod.BinaryQuadraticModel.from_ising(
        {"a": 1.0, "b": -2.0, "c": 0.5},
        {("a", "b"): 3.0, ("b", "c"): -1.5},
        offset=7.0,
    )
    second = dimod.BinaryQuadraticModel.from_ising(
        {"c": 0.5, "b": -2.0, "a": 1.0},
        {("c", "b"): -1.5, ("b", "a"): 3.0},
        offset=-100.0,
    )
    x, y = logical_vectors(first, second)
    np.testing.assert_allclose(x, y)
    print("Reference:", x)
    print("Aligned:  ", y)

    # ------------------------------------------------------------------------
    # Exact landscape identities
    # ------------------------------------------------------------------------
    print("\n5. Exact landscape identities")

    altered = dimod.BinaryQuadraticModel.from_ising(
        {"a": 0.8, "b": -2.1, "c": 0.0},
        {("a", "b"): 2.7, ("b", "c"): -1.0},
        offset=100.0,
    )
    x, y = logical_vectors(first, altered)

    states = np.array(list(product((-1, 1), repeat=3)))
    labels = list(first.variables)

    E1 = first.energies((states, labels))
    E2 = altered.energies((states, labels))

    # Remove arbitrary constant energy offsets.
    E1 = E1 - E1.mean()
    E2 = E2 - E2.mean()

    enumerated_correlation = np.corrcoef(E1, E2)[0, 1]
    analytical_correlation = landscape_correlation(x, y)
    enumerated_rms = np.sqrt(np.mean((E1 - E2) ** 2))
    analytical_rms = np.linalg.norm(x - y)
    np.testing.assert_allclose(enumerated_correlation, analytical_correlation)
    np.testing.assert_allclose(enumerated_rms, analytical_rms)

    assert np.max(np.abs(E1 - E2)) <= (energy_error_bound(x, y) + 1e-12)

    print("Enumerated correlation:", enumerated_correlation)
    print("Analytical correlation:", analytical_correlation)
    print("Enumerated RMS error:", enumerated_rms)
    print("Analytical RMS error:", analytical_rms)
    print("Maximum observed error:", np.max(np.abs(E1 - E2)))
    print("Theoretical bound:", energy_error_bound(x, y))

    # ------------------------------------------------------------------------
    # Small physical representation
    # ------------------------------------------------------------------------
    print("\n6. Physical range and chain metrics")

    hw = Hardware.ideal_zephyr(m=2)
    graph = hw.graph
    a, b, c = next((a, b, c) for a, b in graph.edges for c in graph[a] if c in graph[b])
    logical = dimod.BinaryQuadraticModel.from_ising({"x": 2.0, "y": -0.5}, {("x", "y"): 4.0})
    embedding = {"x": [a, b], "y": [c]}

    model = PhysicalModel(logical, hw, embedding)
    candidate = model.allocate(fields="uniform", couplers="uniform", chain_strength=4.0)

    ranges = range_metrics(candidate, hw)
    chains = chain_metrics(candidate)
    cuts = cut_metrics(candidate)

    # Physical fields: 1, 1, -0.5
    # Problem couplers: 2, 2
    # Chain coupler: -4
    #
    # Each qubit of chain x carries:
    #     load = 1 + 2 = 3
    #     support = 4
    #
    # Qubit y carries:
    #     load = 0.5 + 4 = 4.5
    assert np.isclose(ranges["max_h"], 1.0)
    assert np.isclose(ranges["max_J"], 2.0)
    assert np.isclose(ranges["max_F"], 4.0)
    assert np.isclose(ranges["peak_problem"], 2.0)
    assert np.isclose(ranges["peak_physical"], 2.0)
    assert np.isclose(ranges["scale_factor"], 0.5)
    assert np.isclose(chains["max_load"], 4.5)
    assert np.isclose(chains["max_load_ratio"], 0.75)
    assert np.isclose(cuts["max_cut_ratio"], 0.75)
    assert cuts["ground_state_integrity_certified"]
    assert chain_cut_ratios(candidate, unit_bonds=True) == {"x": 3., "y": 0.}
    assert coefficient_quantiles([-4., 0., 2.])["p50"] == 3.
    assert coefficient_quantiles([0.])["p99"] is None

    print("\nRange metrics")
    print(json.dumps(ranges, indent=2))

    print("\nChain metrics")
    print(json.dumps(chains, indent=2))

    print("\nCut metrics")
    print(json.dumps(cuts, indent=2))

    # ------------------------------------------------------------------------
    # Weaker chain
    # ------------------------------------------------------------------------
    print("\n7. Reduced chain strength")

    weak = model.allocate(fields="uniform", couplers="uniform", chain_strength=2.0)
    weak_cuts = cut_metrics(weak)

    assert np.isclose(weak_cuts["max_cut_ratio"], 1.5)
    assert not weak_cuts["ground_state_integrity_certified"]
    assert chain_cut_ratios(weak, unit_bonds=True) == chain_cut_ratios(candidate, unit_bonds=True)

    print(json.dumps(weak_cuts, indent=2))

    # ------------------------------------------------------------------------
    # Ideal programming
    # ------------------------------------------------------------------------
    print("\n8. Ideal programming")

    ideal_cycle = model.program(candidate)
    ideal_metrics = landscape_metrics(candidate, ideal_cycle)

    assert np.isclose(ideal_metrics["normalized_error"], 0.0)
    assert np.isclose(ideal_metrics["shape_loss"], 0.0)
    assert np.isclose(ideal_metrics["landscape_correlation"], 1.0)

    print(json.dumps(ideal_metrics, indent=2))

    # ------------------------------------------------------------------------
    # Finite-resolution programming
    # ------------------------------------------------------------------------
    print("\n9. Finite-resolution programming")

    config = ProgrammingConfig(dac_step_h=1.0, dac_step_j=0.25)
    cycle = model.program(candidate, config, seed=42)
    metrics = evaluate(candidate, hw, cycle, include_cuts=True)

    # Scale = 0.5.
    # Scaled fields = 0.5, 0.5, -0.25.
    # The emulator uses np.rint, which rounds 0.5 to zero.
    assert metrics["resolution"]["h"]["erased"] == 3
    assert metrics["resolution"]["J"]["erased"] == 0
    assert metrics["landscape"]["logical_erased"] == 2
    assert metrics["landscape"]["normalized_error"] > 0.0
    assert metrics["landscape"]["shape_loss"] > 0.0

    print("\nResolution")
    print(json.dumps(metrics["resolution"], indent=2))

    print("\nLandscape")
    print(json.dumps(metrics["landscape"], indent=2))

    print("\nAll r2_objectives checks passed.")
