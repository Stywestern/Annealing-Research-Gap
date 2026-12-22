# Thesis handoff — dynamic-range-aware quantum annealing embeddings

## Start here

The emulator and DC-OPF benchmark detour is complete. Resume work in `solvers/range_embedding/`. The thesis question is whether a better embedding and distribution of logical Ising coefficients can preserve more of the problem under Zephyr hardware constraints and improve solution quality before classical descent. Start with a read-only review of the current algorithm and how it connects to the rebuilt emulator. Check for stale interfaces before proposing changes.

## Working preferences

- Read files freely. Ask for explicit permission before running project code or tests. Edit source only when the user explicitly authorizes the named file. Otherwise paste proposed code in chat.
- Prefer compact, readable Python, grouped statements, and short section comments. Keep argument lists together when practical. Give complete replacement files when requested.
- Keep small checks under `if __name__ == "__main__":` and use demonstrations for integration. Avoid duplicated reporting. Keep replies focused to conserve context.

## Current pipeline

- `solvers/qubo_formulator.py` builds DC-OPF BQMs via `QuboFormulator.formulate(net)`. Keep bound tightening to reduce qubit counts. Radix and bounded encodings are the main interests.
- `solvers/simulated_quantum_annealing/` contains the general BQM emulator. Read `s2_embedding.py` and `emulator.py` first. The other stages are `s1_hardware.py`, `s3_samplers.py`, and `s4_postprocess.py`. `demonstration.py` shows integration.
- SAFreezeout is a deliberate classical proxy for studying hardware effects. Quantum dynamics are deferred. The emulator handles programming, sampling, chain resolution, and optional descent.
- `solvers/emulated_qpu_solver.py` adapts the emulator to OPF. Use `solver.solve_opf(net, embedding=mapping, builder=builder)` or supply a matching embedding and physical SPIN BQM. For detailed programming diagnostics use `EmulatedQPU.sample(..., keep_programs=True)` directly.
- `scripts/opf_annealing_benchmark.py` runs classical DC-OPF, exact discrete, logical SA, and emulated QPU. It currently uses the emulator's default embedding search. Custom embedding comparisons still need to be wired into the experiment.

## Verified case5 baseline

The user ran all four solvers. See `output/case5/run_performance_report_P10B_h054d7af4.json` and `output/case5/run_report_P10B_20261211T125031010480Z.json`. DC-PTDF, bounded encoding, 10 MW grid, 5 seeds, 1,000 reads per seed, 10,000 sweeps. Ideal Zephyr Z12, DAC steps h = 0.01 and J = 0.005, ICE sigma = 0.01 each.

- Continuous optimum €17,479.90/h. Strict discrete optimum €17,510/h. Relaxed discrete optimum €16,910/h allows 9.926 MW overload under the 10 MW tolerance. Slack pricing was checked against all 12 saved dispatches.
- 42 logical bits, 165 physical qubits, maximum chain length 5, logical Ising dynamic range 4,209.6, scale about 2.97e-5. Mean broken-chain fraction about 14.8%.
- Logical SA had 4,998/5,000 feasible reads. Emulator had 437/5,000 (8.74%) after chain resolution and 5,000/5,000 after logical descent. These use relaxed feasibility. Mean selected emulator cost after descent was €18,348/h.

## Next experiment

Compare the existing embedding against the thesis method on the same BQM, hardware settings, read budget, and matched seeds. Track coefficient loss after programming, scaling, chain breaks, raw feasibility, and best feasible raw cost. Report descent separately. The solver selects by feasible QUBO energy, which can differ from minimum feasible dispatch cost. The baseline alone cannot isolate the effect of dynamic range.
