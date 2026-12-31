# Quantum Digital Twin — thesis handoff

Work in `solvers/range_embedding/`. We are on **Step 1**. Which properties of an acceptable minor embedding help us find feasible DC-OPF dispatches closer to the economic optimum? Find cheap predictors first, then design an objective and eventually improve search. Leave R1–R5, PTDF, line limits and sampler unchanged during this study.

## Current study

- `dataset_generator.py` builds a resumable study in `out/embedding_dataset/`. Defaults include 30 proposed grids, at most 50 logical spins, 5/10 MW steps, classical embedding methods and 30 seeds × 100 reads. The Zephyr emulator uses classical simulated annealing. Hardware performance remains untested.
- Compare mappings within one formulation, budget and programming policy. Use the random cohort for primary estimates. Matched pairs and 27 programming settings on selected controls probe mechanisms. Separate feasibility gains from lower EUR/h costs when both batches succeed. Use the discrete optimum at the same MW step.
- `DATASET_FEATURES.md` gives definitions and older hypotheses about integrity, Hamiltonian preservation, distinguishability and dynamic accessibility. Its large-grid proposal is superseded.

## Next conversation

Only temporary checks had run at handoff. Check for new exports. Start with `analysis.py` at `last_stage=3` and read `out/analysis/summary.md`. Discuss coverage, reliability, variance and proxy rankings before advancing to 8 (mechanisms) or 10 (selection on unseen development families). Keep `final_model=None` until the user freezes a selector for the reserved grids. Earlier proxy gains are exploratory.

## Working preferences

Use WSL Ubuntu and `.qudigtwin/bin/python`. Read freely. Ask before running project code or tests. Edit only authorized files. The user usually runs experiments. Keep Python compact with settings in the execution block.
