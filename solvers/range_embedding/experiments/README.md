# Range embedding experiments

Run the scripts directly after editing their execution blocks. Results stay under
`solvers/range_embedding/out/`. The checks inside the R1–R5 modules remain separate.

## Start with embedding search

Run `benchmark_embedding_search.py` with `profile = "full"` and `stage = "full"`.
This uses the frozen parameters from `calibration_final_v1/parameters.json`.
The full profile runs 93 configurations with two search seeds each. It uses
the original six families plus case9 and case30. The case9 encoding index is
stored in the size column. All searches retain Ocean allocation.

| Comparison | Question |
| --- | --- |
| Original vs Only + switch | Which construction changes help on their own? |
| A vs Original | Do all five construction changes work together? |
| A guided vs A | Does scoring partial induced problems help? |
| Only + move vs Original | Can the move improve the same frozen starting layout? |
| Fixed vs greedy | Does accepting improvements help beyond one-step neighbours? |
| Anneal, tabu, momentum, adaptive vs greedy | Which policy improves the same starting layout? |
| Guided vs unguided per target | Does optimizing during construction beat selecting by that target at completion? |
| Guided vs Compact and Minorminer compact | Does guidance beat topology-only selection? |

The primary comparison is A guided / adaptive against Original extended at
64 proposals, using paired normalized decoded energy. Check success rates and
actual evaluation counts too. A uses a shared-route heuristic, balanced bridge
splitting, frontier lookahead, sibling diversity and restart quotas. R2 guides
the default runs. Learned loss, chain imbalance and distortion have their own
arms. Partial scores use the induced logical problem at three depths and incur
extra calls. Randomness is controlled by paired seeds.

Results go to `search_stages_v1/full`. Read `report.md`, `paired.csv`,
`by_problem.csv`, `budgets.csv` and `trials.csv`. Each job stores the search
history, final layouts and matched seed samples. A refinement history continues
its parent. Minorminer compact reuses the same Minorminer proposals. The budget
table compares incumbent losses only for runs reaching each checkpoint.

The search stage writes results before sampling starts. The full stage samples
each distinct winner once per job, using three matched seeds of 100 reads.
Use `stage = "search"` for search alone or `stage = "report"` to summarize completed
jobs. Restart with the same settings to resume. Parallelism and worker count
can change. The first quick benchmark remains in `embedding_search/quick`.

## Earlier experiments

| Script | Purpose |
| --- | --- |
| `generate_embedding_candidates.py` | Generate layouts, allocations and programming measurements for the original studies. |
| `sample_embedding_candidates.py` | Sample the generated candidates with the emulator. |
| `analyze_embedding_candidates.py` | Analyze those saved measurements and reads. |
| `benchmark_problem_families.py` | Build the diverse problem suite and assess objective weights. |
| `analyze_chain_stability.py` | Reconstruct the diverse suite and compare break predictors and interaction models. |
| `compare_embedding_objectives.py` | Fit on the diverse suite and compare objectives on fresh configurations. |

The last three scripts retain the original `calibration_diverse_v1`,
`calibration_interactions_v1` and `calibration_final_v1` output directories.
The two sampling benchmarks default to `stage = "report"` for existing completed
runs. Use a fresh output directory for new sampling if the source fingerprint
has changed. Report mode regenerates derived tables while preserving raw trials.

R2 combines maximum and RMS imbalance. Legacy R2 uses maximum imbalance alone.
Archived reports retain their original labels. The comparison script translates
the original trial columns when reading them.
