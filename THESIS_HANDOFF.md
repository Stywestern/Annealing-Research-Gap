# Quantum Digital Twin — thesis handoff

This project studies how quantum annealing could be used for DC optimal power flow (DC-OPF). We encode generator dispatch and grid constraints as a QUBO, sample candidate schedules, and compare their feasibility and generation cost against classical solutions.

Most experiments so far used a local emulator with classical simulated annealing on a Zephyr hardware graph. These results do not establish performance on a physical D-Wave processor.

## Repository map

- `solvers/qubo_formulator.py` builds the optimization model from a power network and decodes samples into dispatches.
- `solvers/exact_discrete_solver.py` computes a reference optimum on the same dispatch grid. `classical_ip_solver.py` and `simulated_annealing_solver.py` provide additional baselines.
- `solvers/simulated_quantum_annealing/` contains the general-purpose emulator, including hardware constraints, embedding, sampling and postprocessing. `solvers/emulated_qpu_solver.py` connects it to OPF.
- `solvers/range_embedding/` contains earlier research on mapping logical variables and coefficients to physical qubits. Its `experiments/` directory holds benchmarks and analysis scripts. Saved results live in `out/`.
- `scripts/` contains OPF benchmarks, batch runners and results analysis. General solver outputs live in `output/`. Custom grids live in `homemade_grids/`.

## Working preferences

We use WSL Ubuntu and the local `.qudigtwin/` Python environment. Keep code compact and readable, with experiment settings in the script's execution block. Read files freely. Ask before running project code or tests, and edit only files the user authorizes. The user normally runs experiments.

The next research direction is open. Treat the embedding studies and `embedding_progress_report.tex` as background. No previous experiment needs to be resumed.
