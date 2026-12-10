"""
End-to-end demonstration of the emulated quantum annealer.

A small five-bus DC-OPF problem is formulated as a QUBO, embedded onto
Zephyr hardware, programmed, sampled and decoded.

The analytical reference solution is:

    Slack     0 MW
    Gen 1    90 MW
    Gen 2   100 MW

    Total cost: 3750 EUR

All intermediate Hamiltonians and postprocessing stages originate from
the actual emulation experiment.
"""

from copy import copy

import dimod
import numpy as np
import pandapower as pp

from solvers.qubo_formulator import QuboFormulator

from solvers.simulated_quantum_annealing import (
    Hardware, Schedule, ProgrammingConfig,
    SAFreezeout, DescentConfig, EmulatedQPU,
    IsingArrays, select_best,
)


# ============================================================================
# 1. Experiment settings
# ============================================================================

FORMULATION = {
    "formulation": "dc_ptdf",
    "mw_precision": 10.0,
    "encoding": "radix",
    "penalty_safety": 1.0,
    "tighten_bounds": True,
    "presolve_line_screen": True,
    "decode_with_full_ptdf": True,
    "rebalance_slack": False,
}

HW_M = 2
HW_T = 4

DAC_STEP_H = 0.01
DAC_STEP_J = 0.005

ICE_H = 0.01
ICE_J = 0.01

FREEZE_S = 0.6
NUM_SWEEPS = 1000

NUM_READS = 2000
READS_PER_PROGRAMMING = 100

EMBEDDING_METHODS = ("clique", "minorminer")
EMBEDDING_SEEDS = (0, 1, 2)

SEED = 42

REFERENCE_COST = 3750.0
MAX_EXACT_VARIABLES = 18

# Limit the number of individual coefficients printed in each table.
PRINT_LIMIT = 20


# ============================================================================
# 2. Electrical network
# ============================================================================

def custom_problem():
    """Five buses, three dispatchable assets, two loads and seven lines."""

    net = pp.create_empty_network(name="5-Bus Natural OPF")

    # Buses
    buses = [
        pp.create_bus(
            net, vn_kv=230, min_vm_pu=0.9, max_vm_pu=1.1,
            name=f"Bus {i}"
        )
        for i in range(5)
    ]

    b0, b1, b2, b3, b4 = buses

    # Dispatchable generation
    ext = pp.create_ext_grid(
        net, bus=b0, vm_pu=1.0,
        min_p_mw=0.0, max_p_mw=150.0, name="Slack"
    )

    g1 = pp.create_gen(
        net, bus=b1, p_mw=0,
        min_p_mw=0.0, max_p_mw=150.0,
        controllable=True, name="Gen 1"
    )

    g2 = pp.create_gen(
        net, bus=b3, p_mw=0,
        min_p_mw=0.0, max_p_mw=100.0,
        controllable=True, name="Gen 2"
    )

    # Loads
    pp.create_load(net, bus=b2, p_mw=120.0, name="Load 1")
    pp.create_load(net, bus=b4, p_mw=70.0, name="Load 2")

    # Transmission lines
    line_params = {
        "length_km": 1.0,
        "r_ohm_per_km": 1.0,
        "x_ohm_per_km": 10.0,
        "c_nf_per_km": 0.0,
    }

    lines = [
        (b0, b1, 0.30),
        (b1, b2, 0.25),
        (b0, b3, 0.30),
        (b1, b3, 0.20),
        (b2, b3, 0.25),
        (b2, b4, 0.20),
        (b3, b4, 0.20),
    ]

    for u, v, limit in lines:
        pp.create_line_from_parameters(
            net, u, v, max_i_ka=limit,
            name=f"L{u}-{v}", **line_params
        )

    # Linear generation costs
    pp.create_poly_cost(net, ext, "ext_grid", cp1_eur_per_mw=45.0)
    pp.create_poly_cost(net, g1, "gen", cp1_eur_per_mw=25.0)
    pp.create_poly_cost(net, g2, "gen", cp1_eur_per_mw=15.0)

    return net


# ============================================================================
# 3. Small reporting utilities
# ============================================================================

def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def check(condition, message):
    """Stop on an inconsistent pipeline transformation."""

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def coefficient_stats(name, values):
    """Display the magnitude range of nonzero coefficients."""

    values = np.asarray(values, dtype=float)

    nonzero = np.abs(values[values != 0])

    if not nonzero.size:
        print(f"{name:<24} No nonzero coefficients")
        return

    minimum = nonzero.min()
    maximum = nonzero.max()

    print(
        f"{name:<24} "
        f"count={len(nonzero):4d}   "
        f"min={minimum:12.6g}   "
        f"max={maximum:12.6g}   "
        f"range={maximum / minimum:12.6g}"
    )


def print_ising(ar):
    """Display linear and quadratic Ising coefficients."""

    print("\nLinear fields")

    for i, (label, value) in enumerate(zip(ar.labels, ar.h)):
        if i >= PRINT_LIMIT:
            print(f"... {len(ar.h) - i} additional fields")
            break

        print(f"  {str(label):<24} {value:14.6f}")

    print("\nCouplings")

    for k, (i, j, value) in enumerate(zip(ar.rows, ar.cols, ar.J)):
        if k >= PRINT_LIMIT:
            print(f"... {len(ar.J) - k} additional couplings")
            break

        label = f"{ar.labels[i]} -- {ar.labels[j]}"

        print(f"  {label:<24} {value:14.6f}")

    print()

    coefficient_stats("Fields", ar.h)
    coefficient_stats("Couplings", ar.J)
    coefficient_stats("Combined", np.r_[ar.h, ar.J])


# ============================================================================
# 4. Reference solution and logical decoding
# ============================================================================

def reference_solution(net):
    """Verify the known economic dispatch using a DC power flow."""

    reference = copy(net)

    # Avoid modifying the generator and result tables of the original network.
    reference = reference.deepcopy() if hasattr(reference, "deepcopy") else None

    if reference is None:
        from copy import deepcopy
        reference = deepcopy(net)

    reference.gen.loc[0, "p_mw"] = 90.0
    reference.gen.loc[1, "p_mw"] = 100.0

    pp.rundcpp(reference)

    slack = float(reference.res_ext_grid.p_mw.iloc[0])
    gen1 = float(reference.res_gen.p_mw.iloc[0])
    gen2 = float(reference.res_gen.p_mw.iloc[1])

    cost = 45.0 * slack + 25.0 * gen1 + 15.0 * gen2

    print("Reference generation")

    print(f"Slack       {slack:10.4f} MW")
    print(f"Gen 1       {gen1:10.4f} MW")
    print(f"Gen 2       {gen2:10.4f} MW")
    print(f"Total       {slack + gen1 + gen2:10.4f} MW")

    print(f"\nReference cost: {cost:.2f} EUR")

    print("\nReference line flows")
    print(f"{'Line':<12} {'Flow (MW)':>14} {'Limit (MW)':>14}")

    feasible = True

    for idx, line in reference.line.iterrows():
        flow = float(reference.res_line.at[idx, "p_from_mw"])
        voltage = float(reference.bus.at[line.from_bus, "vn_kv"])

        limit = np.sqrt(3) * voltage * line.max_i_ka

        print(f"{line['name']:<12} {flow:14.4f} {limit:14.4f}")

        if abs(flow) > limit + 1e-6:
            feasible = False

    check(abs(slack) < 1e-5, "Reference dispatch balances the demand")
    check(feasible, "Reference dispatch satisfies transmission limits")
    check(np.isclose(cost, REFERENCE_COST, atol=1e-4), "Reference cost is 3750 EUR")


def decode(fm, net, sample):
    """Decode one binary solution using the original QUBO formulator."""

    dispatch, sgen, slack, cost, feasibility = fm._decode_solution(
        dict(sample), net
    )

    return {
        "slack": float(slack[0]["p_mw"]),
        "gen1": float(dispatch[0]["p_mw"]),
        "gen2": float(dispatch[1]["p_mw"]),

        "cost": float(cost),
        "feasible": bool(feasibility["is_feasible"]),

        "imbalance": float(feasibility["raw_imbalance_mw"]),
        "line_violation": float(feasibility["max_line_violation_mw"]),
    }


def print_dispatch(solution):
    print(f"Slack:              {solution['slack']:10.3f} MW")
    print(f"Gen 1:              {solution['gen1']:10.3f} MW")
    print(f"Gen 2:              {solution['gen2']:10.3f} MW")

    print(f"Generation cost:    {solution['cost']:10.3f} EUR")
    print(f"Power imbalance:    {solution['imbalance']:10.3f} MW")
    print(f"Line violation:     {solution['line_violation']:10.3f} MW")
    print(f"Feasible:           {solution['feasible']}")


def exact_reference(bqm, fm, net):
    """Find the exact logical ground state when enumeration is inexpensive."""

    if len(bqm.variables) > MAX_EXACT_VARIABLES:
        print("\nExact enumeration skipped because the QUBO is too large")
        return None

    exact = dimod.ExactSolver().sample(bqm)

    minimum = float(exact.first.energy)
    solution = decode(fm, net, exact.first.sample)

    print(f"\nEnumerated {len(exact):,} logical states")
    print(f"Exact minimum QUBO energy: {minimum:.8f}")

    print("\nLowest-energy logical dispatch")
    print_dispatch(solution)

    if not solution["feasible"]:
        print("[WARNING] The first logical ground state is infeasible")

    elif not np.isclose(solution["cost"], REFERENCE_COST, atol=0.01):
        print("[WARNING] Logical ground-state cost differs from the DC-OPF reference")

    else:
        print("[PASS] Logical ground state recovers the known economic dispatch")

    return minimum


# ============================================================================
# 5. Hardware programming diagnostics
# ============================================================================

def show_program(problem, program):
    """Inspect the actual Hamiltonian used in the first programming cycle."""

    print("Binding constraint:", program.binding)
    print(f"Common scaling factor: {program.factor:.10g}")

    print("\nCandidate scaling limits")

    for name, value in program.limits.items():
        print(f"  {name:<16} {value:.10g}")

    # Linear coefficient transformations.
    print("\nPhysical fields")

    print(
        f"{'Qubit':<10} {'Ideal':>13} {'Scaled':>13} "
        f"{'DAC':>13} {'Corrected':>13} {'Realized':>13}"
    )

    for i, q in enumerate(program.ideal.labels[:PRINT_LIMIT]):
        print(
            f"{q:<10} "
            f"{program.ideal.h[i]:13.6g} "
            f"{program.scaled.h[i]:13.6g} "
            f"{program.quantised.h[i]:13.6g} "
            f"{program.corrected.h[i]:13.6g} "
            f"{program.noisy.h[i]:13.6g}"
        )

    # Physical interaction transformations.
    print("\nPhysical couplings")

    print(
        f"{'Coupler':<14} {'Type':<9} {'Ideal':>12} {'Scaled':>12} "
        f"{'DAC':>12} {'Corrected':>12} {'Realized':>12}"
    )

    ar = program.ideal

    for k in range(min(PRINT_LIMIT, ar.n_couplers)):
        u = ar.labels[ar.rows[k]]
        v = ar.labels[ar.cols[k]]

        label = f"{u}-{v}"
        kind = "chain" if problem.is_chain[k] else "problem"

        print(
            f"{label:<14} {kind:<9} "
            f"{ar.J[k]:12.6g} "
            f"{program.scaled.J[k]:12.6g} "
            f"{program.quantised.J[k]:12.6g} "
            f"{program.corrected.J[k]:12.6g} "
            f"{program.noisy.J[k]:12.6g}"
        )

    # Coefficient losses and control errors.
    diagnostics = program.diagnostics()

    print("\nCoefficient resolution")

    for key in ("h_resolution", "J_resolution"):
        stats = diagnostics[key]

        print(
            f"{key:<20} "
            f"{stats['zeroed']} / {stats['nonzero_before']} zeroed "
            f"({stats['zeroed_pct']:.2f}%)"
        )

    print("\nProgramming errors")
    print(f"{'Error':<24} {'Mean abs.':>13} {'RMSE':>13} {'Maximum':>13}")

    for key in (
        "dac_error_h", "dac_error_j",
        "correction_error_j",
        "ice_error_h", "ice_error_j",
        "total_error_h", "total_error_j",
    ):
        stats = diagnostics[key]

        print(
            f"{key:<24} "
            f"{stats['mae']:13.6g} "
            f"{stats['rmse']:13.6g} "
            f"{stats['max']:13.6g}"
        )

    print("\nCoupling-group corrections")

    for key, value in program.correction.items():
        print(f"  {key:<24} {value}")


def check_program(hw, program):
    """Verify normalization and hardware constraints before analog noise."""

    target = program.target
    scaled = program.scaled
    corrected = program.corrected

    factor = program.factor

    assert np.allclose(scaled.h, target.h * factor)
    assert np.allclose(scaled.J, target.J * factor)

    h_min, h_max = hw.h_range
    j_min, j_max = hw.j_range
    g_min, g_max = hw.per_group_coupling_range

    tol = 1e-9

    assert np.all(corrected.h >= h_min - tol)
    assert np.all(corrected.h <= h_max + tol)

    assert np.all(corrected.J >= j_min - tol)
    assert np.all(corrected.J <= j_max + tol)

    assert np.all(program.group_sums_corrected >= g_min - tol)
    assert np.all(program.group_sums_corrected <= g_max + tol)

    # The correction procedure must remain on the DAC grid.
    if program.config.dac_step_h is not None:
        codes = corrected.h / program.config.dac_step_h
        assert np.allclose(codes, np.rint(codes), atol=1e-8, rtol=0)

    if program.config.dac_step_j is not None:
        codes = corrected.J / program.config.dac_step_j
        assert np.allclose(codes, np.rint(codes), atol=1e-8, rtol=0)


# ============================================================================
# 6. Logical solution quality
# ============================================================================

def evaluate_stage(sampleset, fm, net, cache, exact_energy):
    """Evaluate logical solutions while retaining occurrence frequencies."""

    total = 0
    feasible = 0
    optimal = 0
    ground = 0

    best = None
    lowest_energy = None

    # Aggregate identical solutions before performing OPF decoding.
    ss = sampleset.aggregate()

    for row in ss.data(fields=["sample", "energy", "num_occurrences"]):
        count = int(row.num_occurrences)
        energy = float(row.energy)

        key = tuple(int(row.sample[v]) for v in sampleset.variables)

        if key not in cache:
            cache[key] = decode(fm, net, row.sample)

        solution = cache[key]

        total += count

        if lowest_energy is None or energy < lowest_energy["energy"]:
            lowest_energy = {**solution, "energy": energy}

        if exact_energy is not None and np.isclose(
            energy, exact_energy, atol=1e-6, rtol=1e-10
        ):
            ground += count

        if not solution["feasible"]:
            continue

        feasible += count

        if np.isclose(solution["cost"], REFERENCE_COST, atol=0.01, rtol=0):
            optimal += count

        if best is None or solution["cost"] < best["cost"]:
            best = {**solution, "energy": energy}

    return {
        "reads": total,
        "unique": len(ss),

        "feasible": feasible,
        "optimal": optimal,
        "ground": ground,

        "feasible_pct": 100.0 * feasible / total if total else 0.0,
        "optimal_pct": 100.0 * optimal / total if total else 0.0,

        "ground_pct": (
            100.0 * ground / total
            if total and exact_energy is not None else None
        ),

        "best": best,
        "lowest_energy": lowest_energy,
    }


# ============================================================================
# 7. Complete demonstration
# ============================================================================

def run_pipeline():

    # ------------------------------------------------------------------------
    # Original electrical network
    # ------------------------------------------------------------------------

    section("1. Electrical network and reference dispatch")

    net = custom_problem()

    print(f"Buses:          {len(net.bus)}")
    print(f"Lines:          {len(net.line)}")
    print(f"Generators:     {len(net.gen)}")
    print(f"External grids: {len(net.ext_grid)}")
    print(f"Total demand:   {net.load.p_mw.sum():.2f} MW\n")

    reference_solution(net)

    # ------------------------------------------------------------------------
    # QUBO formulation
    # ------------------------------------------------------------------------

    section("2. QUBO formulation")

    fm = QuboFormulator(**FORMULATION)
    bqm, complexity = fm._formulate_qubo(net)

    # Strict evaluation without changing the formulation or presolve.
    decoder = copy(fm)
    decoder.feasibility_tol_mw = 1e-6
    decoder.rebalance_slack = False

    n = len(bqm.variables)
    m = len(bqm.quadratic)

    density = 2.0 * m / (n * (n - 1)) if n > 1 else 0.0

    print("Formulation:", FORMULATION["formulation"])
    print("Encoding:", FORMULATION["encoding"])
    print("Precision:", FORMULATION["mw_precision"], "MW")

    print(f"\nBinary variables: {n}")
    print(f"Interactions:     {m}")
    print(f"Density:          {100 * density:.2f}%")
    print(f"Offset:           {bqm.offset:.6f}")

    print("\nQUBO coefficient statistics")

    coefficient_stats("Linear", list(bqm.linear.values()))
    coefficient_stats("Quadratic", list(bqm.quadratic.values()))

    print("\nEncoded dispatch variables")

    for asset in fm._DISPATCH_TYPES:
        for idx, reg in fm.var_registry.get(asset, {}).items():
            name = fm._variable_symbol(asset, idx)

            print(
                f"{name:<12} "
                f"bits={len(reg['bits'])}   "
                f"weights={reg['weights']}"
            )

    exact_energy = exact_reference(bqm, decoder, net)

    # ------------------------------------------------------------------------
    # Logical Ising Hamiltonian
    # ------------------------------------------------------------------------

    section("3. Logical Ising Hamiltonian")

    spin = bqm.change_vartype(dimod.SPIN, inplace=False)
    logical = IsingArrays.from_bqm(spin)

    print(f"Ising offset: {spin.offset:.6f}")

    print_ising(logical)

    # Check QUBO-to-Ising energy equivalence on several binary states.
    rng = np.random.default_rng(SEED)

    binary_states = rng.integers(0, 2, size=(20, n))
    spin_states = 2 * binary_states - 1

    labels = list(bqm.variables)

    binary_energy = bqm.energies((binary_states, labels))
    spin_energy = spin.energies((spin_states, labels))

    check(
        np.allclose(binary_energy, spin_energy, atol=1e-6, rtol=1e-10),
        "QUBO and logical Ising energies agree",
    )

    # ------------------------------------------------------------------------
    # Device construction and embedding
    # ------------------------------------------------------------------------

    section("4. Hardware and minor embedding")

    hw = Hardware.ideal_zephyr(m=HW_M, t=HW_T)
    schedule = Schedule.from_csv()

    programming = ProgrammingConfig(
        dac_step_h=DAC_STEP_H,
        dac_step_j=DAC_STEP_J,
        ice_sigma_h=ICE_H,
        ice_sigma_j=ICE_J,
    )

    sampler = SAFreezeout(
        hw, schedule,
        freeze_s=FREEZE_S,
        num_sweeps=NUM_SWEEPS,
    )

    qpu = EmulatedQPU(
        hardware=hw,
        programming=programming,
        sampler=sampler,
        postprocessing=DescentConfig(),
        seed=SEED,
    )

    print(hw.summary())

    print("Field range:", hw.h_range)
    print("Coupler range:", hw.j_range)
    print("Coupling-group limits:", hw.per_group_coupling_range)
    print("Hardware temperature:", hw.temperature_mk, "mK")
    print("Schedule:", schedule.source)

    print("\nEmbedding candidates")

    candidates = qpu.find_embeddings(
        bqm,
        methods=EMBEDDING_METHODS,
        seeds=EMBEDDING_SEEDS,
        verbose=True,
    )

    label, embedding = select_best(
        candidates, key=("physical", "max_chain", "mean_chain")
    )

    problem = qpu.embed(bqm, embedding)

    print("\nSelected embedding:", label)
    print("Logical variables:", problem.n_logical)
    print("Physical qubits:", problem.n_physical)
    print("Chain couplers:", problem.n_chain_couplers)
    print("Problem couplers:", problem.n_problem_couplers)

    print("\nEmbedding chains")

    for v, chain in problem.embedding.items():
        print(f"  {str(v):<20} {list(chain)}")

    print("\nChain strengths")

    for key, value in problem.strengths.summary().items():
        print(f"  {key:<16} {value}")

    print("\nIdeal physical Hamiltonian")

    coefficient_stats("Physical fields", problem.ideal.h)
    coefficient_stats("Problem couplings", problem.ideal.J[~problem.is_chain])
    coefficient_stats("Chain couplings", problem.ideal.J[problem.is_chain])

    # Direct energy comparison using the same logical states as above.
    positions = {v: i for i, v in enumerate(labels)}

    physical_columns = [
        positions[problem.variables[i]]
        for i in problem.owner
    ]

    physical_states = spin_states[:, physical_columns]

    physical_energy = problem.physical.energies(
        (physical_states, problem.ideal.labels)
    )

    check(
        np.allclose(
            physical_energy,
            spin_energy + problem.offset_difference,
            atol=1e-6, rtol=1e-10,
        ),
        "Intact physical chains preserve logical energies",
    )

    # ------------------------------------------------------------------------
    # Run the entire emulator once
    # ------------------------------------------------------------------------

    section("5. Hardware programming")

    print("DAC field step:", programming.dac_step_h)
    print("DAC coupling step:", programming.dac_step_j)
    print("Field ICE deviation:", programming.ice_sigma_h)
    print("Coupling ICE deviation:", programming.ice_sigma_j)

    result = qpu.sample(
        problem,
        num_reads=NUM_READS,
        reads_per_programming=READS_PER_PROGRAMMING,
        spin_reversal=False,
        chain_break_method="majority",
        postprocess="both",
        keep_stages=True,
        keep_target=True,
        keep_programs=True,
        output_vartype=dimod.BINARY,
        seed=SEED,
    )

    # Inspect the actual first programming cycle instead of recreating it.
    first = result.programs[0]

    show_program(problem, first)

    for program in result.programs:
        check_program(hw, program)

    check(
        len(result.programs) == result.num_cycles,
        "All programming cycles satisfy hardware and DAC constraints",
    )

    # ------------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------------

    section("6. Physical sampling")

    print("Sampler:", type(qpu.sampler).__name__)
    print("Number of reads:", result.num_reads)
    print("Programming cycles:", result.num_cycles)
    print("Sweeps per read:", NUM_SWEEPS)

    print(f"\nFreeze-out fraction: {sampler.freeze_s:.4f}")
    print(f"Effective beta:      {sampler.beta_final():.6f}")
    print(f"Thermal energy:      {1.0 / sampler.beta_final():.6f}")

    print("\nThermal resolution of the first programmed model")

    thermal = sampler.thermal_resolution(first.corrected)

    for key, value in thermal.items():
        print(f"  {key:<24} {value}")

    print("\nProgramming cycles")

    print(
        f"{'Cycle':>7} {'Reads':>7} {'Scale':>13} "
        f"{'Mean energy':>15} {'Min energy':>15}"
    )

    for cycle in result.cycles:
        sampling = cycle.sampling

        print(
            f"{cycle.index:7d} "
            f"{cycle.num_reads:7d} "
            f"{cycle.scale_factor:13.6g} "
            f"{sampling['mean_energy']:15.6f} "
            f"{sampling['min_energy']:15.6f}"
        )

    target = result.raw_target_sampleset

    print("\nFirst five physical samples")
    print(target.record.sample[:5])

    check(len(target) == NUM_READS, "Requested number of physical reads returned")

    check(
        np.all(np.isin(target.record.sample, (-1, 1))),
        "Physical samples contain valid Ising spins",
    )

    # Recalculate the sampled energies from the retained Hamiltonians.
    positions = {q: i for i, q in enumerate(target.variables)}
    columns = [positions[q] for q in problem.ideal.labels]

    for cycle, program in zip(result.cycles, result.programs):
        batch = target.record.sample[cycle.first_read:cycle.last_read, :][:, columns]

        energy = program.noisy.energies(batch)

        assert np.isclose(energy.mean(), cycle.sampling["mean_energy"])
        assert np.isclose(energy.min(), cycle.sampling["min_energy"])

    print("[PASS] Sampler energies agree with the realized Hamiltonians")

    # ------------------------------------------------------------------------
    # Chain resolution and postprocessing
    # ------------------------------------------------------------------------

    section("7. Chain resolution and postprocessing")

    for stage, stats in result.chain_breaks.items():
        print(f"\n{stage.upper()}")

        print(f"Mean broken-chain fraction:       {100 * stats['mean']:.3f}%")
        print(f"Multi-qubit chain break fraction: {100 * stats['multi_qubit_mean']:.3f}%")
        print(f"Reads with a broken chain:        {stats['reads_with_a_break_pct']:.3f}%")
        print(f"Mean broken chains per read:      {stats['broken_chains_mean']:.3f}")

    print("\nIndividual chain-break probabilities")

    raw_breaks = result.chain_breaks["raw"]["per_chain"]
    physical_breaks = result.chain_breaks["physical"]["per_chain"]

    print(f"{'Variable':<20} {'Length':>8} {'Raw':>12} {'Physical':>12}")

    for i, v in enumerate(problem.variables):
        print(
            f"{str(v):<20} "
            f"{len(problem.embedding[v]):8d} "
            f"{100 * raw_breaks[i]:11.2f}% "
            f"{100 * physical_breaks[i]:11.2f}%"
        )

    print("\nDescent statistics")

    print(
        f"{'Stage':<12} {'Flips':>9} {'Changed':>12} "
        f"{'Mean drop':>15} {'Unconverged':>14}"
    )

    for stage, report in result.postprocess_reports.items():
        print(
            f"{stage:<12} "
            f"{report['flips']:9d} "
            f"{report['reads_changed_pct']:11.2f}% "
            f"{report['energy_drop_mean']:15.6g} "
            f"{report['reads_not_converged']:14d}"
        )

        assert report["energy_increased_reads"] == 0

    print("[PASS] No descent operation increased its objective energy")

    # Confirm that returned logical energies refer to the original QUBO.
    for stage, ss in result.stages.items():
        recomputed = bqm.energies((ss.record.sample, list(ss.variables)))

        assert np.allclose(
            recomputed, ss.record.energy,
            atol=1e-6, rtol=1e-10,
        )

    print("[PASS] All logical SampleSet energies match the original QUBO")

    # ------------------------------------------------------------------------
    # OPF decoding and solution quality
    # ------------------------------------------------------------------------

    section("8. Decoded dispatches and solution quality")

    cache = {}
    quality = {}

    for stage, ss in result.stages.items():
        quality[stage] = evaluate_stage(ss, decoder, net, cache, exact_energy)

    print(
        f"{'Stage':<12} {'Reads':>8} {'Unique':>8} "
        f"{'Feasible':>12} {'Optimal':>12} "
        f"{'Ground':>12} {'Best cost':>14}"
    )

    for stage, stats in quality.items():

        best = stats["best"]

        cost = f"{best['cost']:.2f}" if best else "None"

        ground = (
            f"{stats['ground_pct']:.2f}%"
            if stats["ground_pct"] is not None else "N/A"
        )

        print(
            f"{stage:<12} "
            f"{stats['reads']:8d} "
            f"{stats['unique']:8d} "
            f"{stats['feasible_pct']:11.2f}% "
            f"{stats['optimal_pct']:11.2f}% "
            f"{ground:>12} "
            f"{cost:>14}"
        )

    for stage, stats in quality.items():

        print(f"\n{stage.upper()} — Best feasible dispatch")

        if stats["best"] is None:
            print("No feasible solution was found.")

            if stats["lowest_energy"] is not None:
                print("\nLowest-energy dispatch instead:")
                print_dispatch(stats["lowest_energy"])

            continue

        best = stats["best"]

        print_dispatch(best)

        gap = 100.0 * (best["cost"] - REFERENCE_COST) / REFERENCE_COST

        print(f"QUBO energy:        {best['energy']:10.3f}")
        print(f"Optimality gap:     {gap:10.4f}%")

    # ------------------------------------------------------------------------
    # Final overview
    # ------------------------------------------------------------------------

    section("9. Final assessment")

    print(f"Reference DC-OPF cost: {REFERENCE_COST:.2f} EUR")

    if exact_energy is not None:
        print(f"Exact QUBO minimum:    {exact_energy:.8f}")

    print()

    for stage, stats in quality.items():

        if stats["optimal"]:
            print(
                f"[FOUND] {stage:<12} "
                f"3750 EUR in {stats['optimal']} / {stats['reads']} reads"
            )

        elif stats["best"] is not None:
            print(
                f"[MISS]  {stage:<12} "
                f"Best feasible cost: {stats['best']['cost']:.2f} EUR"
            )

        else:
            print(f"[MISS]  {stage:<12} No feasible dispatch")

    print("\nExecution times")

    for name, seconds in result.info["timing"].items():
        print(f"  {name:<24} {seconds:.5f} s")

    print("\nAll numerical pipeline checks passed.")

    return result, quality


# ============================================================================
# 8. Execution
# ============================================================================

if __name__ == "__main__":
    run_pipeline()