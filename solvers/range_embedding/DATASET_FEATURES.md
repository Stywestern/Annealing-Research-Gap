# DC-OPF embedding study • proposed feature dictionary

**Decision to make before generating data.** Given one formulated DC-OPF problem, a fixed programming policy and a fixed sampling budget, which observable properties of a valid mapping help us choose a cheaper feasible dispatch? Which of those relationships change with problem size, precision or chain strength?

The first use is ranking completed mappings. A feature available after routing may eventually guide construction, but an incremental search rule needs its own test. Keep the PTDF and line-limit calculations fixed. The four physical concepts are hypotheses and may overlap.

## What the current archive tells us

- The [original analysis](out/analysis_v3/summary.md) has 150 ready problems on 25 grids. Its 17,999 baseline problem–mapping pairs have 30 matched cycles of 100 reads. Median estimated reliability of their mean economic win was 0.953 across problems. The corresponding median for a batch reaching the exact optimum was 0.338. Replication needs depend on the label.
- The [proxy study](out/proxy_study_v1/summary.md) retained 12,845 acceptable pairs on 147 problems. Its 7.84% held-out R² measures prediction of differences **among mappings of the same problem**. The problem mean was already removed. These estimates and the reliability numbers above use different pools.
- The two contact terms together gave +12.07 percentage points (pp) of economic wins over a uniform choice. The difference from the earlier learned mapping score was +1.70 pp with a grid-group bootstrap interval of −0.30 to +3.93. Treat this as exploratory. The pair lost 5.77 pp on belt48 and 6.04 pp on islands42. All three 10 MW islands42 pools had only three acceptable mappings and were [excluded](out/analysis_v3/03_outcomes/pools.csv).
- The earlier study varied MW step and load. Encoding was radix, penalty multiplier 1.1 and the base sampling schedule fixed. An invariant setting belongs in provenance. Its effect cannot be estimated from those observations.
- The [expanded screen](out/proxy_screen_v1/summary.md) ranked 79 individual scores on the same acceptable pool. The best individual score gained 12.61 pp. Choosing the individual score on other grids gained 9.74 pp. These results motivate replication on new grids. They do not establish a winning objective.

## What to keep and what to add

| Source | Use in the next study |
| --- | --- |
| Existing SQLite records | Keep the logical and physical arrays, per-chain and per-read records, solver references, seeds, attempts and programming settings. The [generator](dataset_generator.py) already defines flat views including `v_runs` and `v_candidates`. |
| Existing analyses | Reuse [geometry and load terms](analysis.py), [physical diagnostics](eda.py), [contact and exchange measures](proxy_study.py) and [the routing screen](proxy_screen.py). The screen already exports [39 new terms](out/proxy_screen_v1/features.csv). Join by problem, mapping and allocation as appropriate. Avoid copying outcomes across allocation arms. |
| New derivations | Compute dispatch-weighted and slack-specific break diagnostics, normalized erasure and held-out label summaries from existing records first. No additional sampling is needed to define them. |
| New observations | New grid families, missing comparison pools and intentionally crossed settings require additional runs. A claim about actual transition paths would require trajectory measurements on a separate instrumented subset. |

## Observation and storage

Keep SQLite for resume, keys, raw arrays and reads. Export two small, flat analysis tables from the same records. Use one consistent schema version and a feature-definition version. Store raw values before any standardization, ranking or imputation.

| Proposed export | One row per | Purpose |
| --- | --- | --- |
| `cycles.csv` | Problem × mapping × programming policy × sampler configuration × replicate | Matched comparisons and variance components. Include failed-to-find-feasible batches. |
| `candidates.csv` | Same combination averaged across the prespecified matched replicates | Ranking and held-out prediction. Record number of complete seeds, means and standard errors. For conditional means also record number of feasible batches. Omit individual seed and run IDs here. |

Keep a separate attempt ledger for failed or rejected embeddings, programming failures and incomplete runs. A failed search or crashed run is missing experimental data. A completed run with zero feasible reads is a measured outcome.

**Conventions.** IDs are immutable strings, counts and seeds integers, flags booleans, physical quantities and rates real-valued. Rates are fractions in [0,1]. Suffixes `_pct` and `_pp` denote percentages and percentage points. Costs are EUR/h. Undefined ratios or conditional values are null with a reason. No surrogate zeros. Use one common set of feasibility and cost tolerances and save it with the study. Keep a companion feature manifest with name, role, unit, grain, earliest availability, source, formula version, null reason and expected direction. Only explicitly approved predictors enter models.

### 1. Keys, provenance and controls

| Columns | Meaning |
| --- | --- |
| `study_id`, `schema_version`, `feature_version`, `grid_family_id`, `network`, `network_id` | Study and derivation versions, related grid family, base case and loaded network snapshot. Group related cases for validation. |
| `problem_id`, `graph_id`, `hardware_id` | Full instance including logical coefficients and formulation, labeled logical adjacency, physical topology snapshot. A graph can serve several problems. |
| `embedding_id`, `chain_set`, `parent_id`, `source_method`, `variant`, `layout_seed` | Assigned mapping, chain geometry ignoring assignments, original mapping if reassigned, algorithm, variant and generation seed. |
| `policy_id`, `allocation_id`, `program_hash`, `sampler_id`, `run_id` | Requested programming settings shared across mappings, particular allocation, actual programmed arrays, sampling configuration and cycle. Match on policy, since allocation IDs differ across mappings. |
| `seed_index`, `seed`, `sampler_seed`, `allocation_seed`, `n_reads` | Matched replicate index, actual random seeds and read budget. Record any noise or gauge seed separately. Verify matching before pairing. |
| `rule`, `strength_multiplier`, `requested_strength`, `precision_bits`, `noise_model`, `correction_rule` | Allocation, nominal strength multiplier, actual requested strength in logical units, programming precision, noise and correction. Keep full parameters with each policy. |
| `sampler`, `sweeps`, `beta_hot_used`, `beta_final`, `freeze_s`, `schedule_id`, `decoder`, `repair` | Actual sampling and decoding settings, including the stored schedule. Use raw majority decoding for the main comparison. |
| `valid`, `acceptable`, `pool_id`, `pool_size`, `selected_for_control`, `status`, `reason` | Structural validity, resource filter, exact comparison set and inclusion history. Preserve the full valid set. Record control selection probabilities when randomized. |

IDs, seeds, reference costs, success flags and inclusion decisions are excluded from predictive features. Use method as a stratification variable and a separate benchmark. Measure search, programming, scoring and sampling times separately in seconds.

### 2. Problem context available before embedding

| Columns | Definition |
| --- | --- |
| `load_factor`, `demand_mw`, `step_mw`, `encoding`, `penalty_multiplier`, `n_bus`, `n_line`, `n_generator` | Applied load, rounded total demand, dispatch resolution, encoding, penalty setting and active grid counts. Preserve the actual QUBO penalty weights and constraint registry. |
| `n_logical`, `n_dispatch`, `n_slack`, `n_edges`, `density`, `degree_max` | Spin counts by role, nonzero logical edges, twice the edge count divided by n(n−1), maximum logical degree. Keep the role of every spin. |
| `h_abs_max`, `j_abs_max`, `h_l1`, `j_l1`, `logical_range`, `load_cv` | Maxima and sums of absolute fields and couplers, ratio of largest to smallest nonzero magnitude across both, and population SD/mean of spin loads. Define load Wᵢ = abs(hᵢ) + Σⱼ abs(Jᵢⱼ). Count each undirected edge once in totals. |
| `dispatch_load_share`, `weight_mw_max`, `n_exchange_pairs` | Fraction of total W on generator bits, largest absolute generator bit weight, number of same-MW bit pairs on different generators. Exclude line slack bits from exchanges. |

The problem columns are shared by every candidate. They can help select an appropriate scoring rule before routing. Only mapping-dependent quantities can distinguish candidates of the same problem. Keep signed h and J, variable-to-asset map, MW weights, costs and constraint coefficients. A feature like grid size can change the usefulness of a contact score even though it is constant across mappings of that grid.

### 3. Features available after routing, before programming

For chain i let Lᵢ be its site count. Let nᵢⱼ count available physical contacts for logical edge i–j, n_qⱼ those touching site q in i, and d_q its internal degree. Consider only nonzero logical interactions. A missing contact on a required edge invalidates the embedding.

| Columns | Definition and role |
| --- | --- |
| `n_physical`, `n_chained`, `mean_length`, `length_sd`, `length_p90`, `longest`, `even_chains` | Occupied qubits, chains with L>1, mean, population SD, 90th percentile, maximum and count of even lengths across all logical spins. The total chain count including singletons is n_logical. Mean length equals n_physical / n_logical. Keep these for interpretation and avoid double-counting them in attribution. |
| `mean_diameter`, `max_diameter`, `branch_sites`, `extra_bonds`, `weighted_length` | Internal shortest-path diameters in edges, sites of internal degree ≥3, internal edges above a spanning tree summed over chains, and Σ WᵢLᵢ / Σ Wᵢ. |
| `active_contacts`, `single_link_share` | Sum of nᵢⱼ and fraction of total absolute logical coupling weight on edges with nᵢⱼ=1. Lower share is the first ranking candidate. |
| `contact_contrast` | For each nontrivial chain take the maximum over its sites of ‖[Jᵢⱼ(n_qⱼ/nᵢⱼ − 1/Lᵢ)]ⱼ‖₂ / d_q. Average over nontrivial chains. Lower is the second ranking candidate. It assumes equal splitting. |
| `peak_rms_per_bond` | For each site with d_q>0 take the square root of (hᵢ/Lᵢ)² plus the sum of squared Jᵢⱼ/nᵢⱼ over individual incident external contacts. Divide the root by d_q and take the maximum. A stress baseline. |

#### Routing scores to carry forward

All scores below are computed before sampling from the logical Ising coefficients and a valid mapping. **Minimize** each score. Equal field and coupler splitting defines the routing estimate even when a subsequent programming experiment uses another allocation. Store any recalculation from programmed coefficients separately. Keep raw scores per problem and mapping, since the same physical chains may carry different logical coefficients.

Use chains with Lᵢ > 1. For site q of chain i, let v_q contain hᵢ/Lᵢ and the signed interaction Jᵢⱼ n_qⱼ/nᵢⱼ for each logical neighbour j. Define Vᵢ as the sum of these site vectors and Dᵢ as the largest ‖v_q − Vᵢ/Lᵢ‖₂ / d_q on the chain. The mean of Dᵢ reproduces `contact_contrast`. Load weighting here uses Bᵢ = ‖Vᵢ‖₂, distinct from the absolute sum Wᵢ in section 2. MW weighting uses the absolute encoded MW step of each dispatch bit and excludes line slack. Normalize weighted means by the sum of eligible weights.

| Column | Definition | Purpose |
| --- | --- | --- |
| `contrast_load` | Mean of Dᵢ weighted by Bᵢ. | Primary inexpensive candidate. Check whether protecting high-load chains improves feasibility. |
| `dispatch_contrast_mw` | MW-weighted mean of Dᵢ over dispatch chains. | Compare MW weighting with load weighting and isolate the additional information from full cuts. |
| `contrast_rms`, `contrast_l1` | Root mean square of Dᵢ. For the second score, replace the Euclidean norm inside Dᵢ with the sum of absolute components, then take the mean over chains. | Test whether high-contrast chains or accumulated deviations matter. |
| `contrast_p90`, `contrast_relative`, `slack_contrast` | 90th percentile of Dᵢ, mean Dᵢ / max(Bᵢ, 10⁻¹⁵), and mean Dᵢ on line slack chains only, respectively. | Tail, relative loading and variable-role checks. |
| `heavy_single_share` | Restrict `single_link_share` to edges at or above the 90th percentile of absolute J, including ties. Use that subset in both numerator and denominator. | Primary candidate for reaching within 1% of the discrete optimum. |
| `single_squared`, `inverse_contacts_squared` | Weight logical edges by Jᵢⱼ² and average the indicator nᵢⱼ = 1 or the reciprocal 1/nᵢⱼ, respectively. | Compare dependence on one contact with the benefit of additional contacts. |
| `inverse_sites` | For each edge count distinct sites touching it at each end. Average the reciprocal of the smaller count with weights abs(Jᵢⱼ). | Distinguish extra physical links from spreading them across different sites. |

For **chain cuts**, consider each bipartition into two nonempty sets S and T once. Let V_S and V_T be the sums of their site vectors. Let b be the number of internal bonds crossing the partition. Define two per-chain maxima over all such partitions.

- **Cut contrast** Kᵢ = max ‖V_S − (size(S)/Lᵢ)Vᵢ‖₂ / b. A high value means a subset carries a disproportionate share of the interactions relative to its internal support.
- **Cut conflict** Fᵢ = max (‖V_S‖₂ + ‖V_T‖₂ − ‖Vᵢ‖₂) / b. This measures cancellation when the two sides' demands are combined.

| Column | Definition | Purpose |
| --- | --- | --- |
| `cut_mw`, `cut_contrast` | MW-weighted dispatch mean of Kᵢ and unweighted mean of Kᵢ over all nontrivial chains, respectively. | Primary cut candidate and its unweighted control. |
| `cut_conflict_mw`, `cut_conflict` | The same two aggregations of Fᵢ. | Compare cancellation with disproportionate loading. |

The exact implementation enumerates 2^(Lᵢ−1) − 1 cuts and currently stops above 12 sites. Record unsupported scores as missing in the next dataset, retain the mapping, and version any approximation independently. Save per-chain Dᵢ, Kᵢ, Fᵢ, Bᵢ, MW weight, role, length and eligible counts alongside physical sites, internal edges and contact endpoints. A missing eligible set has a null score. Use linear interpolation for quantiles. The screen's `contact_load_rms` is a monotone transformation of `inverse_contacts_squared` within one problem, so count them once in an ablation.

**Which signals can the data separate?** Every cut of a two- or three-site chain isolates a single site, so Kᵢ = Dᵢ. Larger chains allow a difference. Store `n_dispatch_ge4` (number of dispatch chains with Lᵢ ≥ 4) and `cut_excess_mw` (cut_mw − dispatch_contrast_mw). Compare the two scores on the same eligible mappings.

In the [archived screening panel](out/proxy_screen_v1/features.csv), the sets of minimum-score mappings for `cut_mw` and `dispatch_contrast_mw` had no overlap in 68 of 147 problems. Joining the [chain set IDs](out/analysis_v3/04_properties/predictors.csv) by problem and embedding revealed 87 problems with at least one pair on identical physical chains that the scores ranked in opposite order. In 32 problems both scores differed by more than 5% relative to their respective lower values in such a pair. The 5% check describes available variation. It is not an inclusion rule.

**Proposed ablation controls.** The three proposed scores use the same per-chain values and require no extra sampling. Compare rows 1 and 2 to test excluding slack, rows 2 and 3 to test MW weighting, and rows 1 and 4 to test load weighting. Compare columns within one row to test the extra information from multi-site cuts.

| Eligible nontrivial chains and weights | Site maximum Dᵢ | Cut maximum Kᵢ |
| --- | --- | --- |
| All, equal weights | `contact_contrast` | `cut_contrast` |
| Dispatch only, equal weights | `dispatch_contrast` (proposed) | `dispatch_cut` (proposed) |
| Dispatch only, absolute MW | `dispatch_contrast_mw` | `cut_mw` |
| All, logical vector norm Bᵢ | `contrast_load` | `cut_load` (proposed) |

#### Evidence for prioritization

Gains below are percentage points against a uniform acceptable mapping in the [individual score results](out/proxy_screen_v1/singles.csv). Each grid has equal weight. Large means at least 60 logical spins. Only belt48 and islands42 contributed. The large-grid gains of the load- and MW-weighted site scores came mainly from finding feasible dispatches. No individual score clearly beat the previous pair in the paired grid bootstrap.

| Minimized score | Economic win gain | Feasible batch gain | Within 1% gain | Large-grid win gain |
| --- | ---: | ---: | ---: | ---: |
| `cut_mw` | +12.61 | +10.06 | +1.19 | +1.95 |
| `contrast_load` | +12.32 | +11.23 | +1.66 | +16.83 |
| `contrast_rms` | +11.87 | +10.10 | +1.48 | +12.62 |
| `contrast_l1` | +11.57 | +9.57 | +1.50 | +12.54 |
| `cut_conflict_mw` | +11.55 | +9.32 | +2.01 | +6.59 |
| `dispatch_contrast_mw` | +11.51 | +9.17 | +1.64 | +17.35 |
| `heavy_single_share` | +10.73 | +6.30 | +2.22 | −5.49 |

**Frozen exploratory benchmark.** Within a fixed pool, minimize the equally weighted mean of the midrank percentiles of single-link share and contact contrast. Save both raw terms. Recompute the combined score for each pool. Neither term requires sampled data. Their earlier individual gains were +9.22 and +10.78 pp.

### 4. Program-dependent features available before sampling

Use deterministic, corrected programmed coefficients before random sampling noise. A realized noise draw or future read is unavailable to the ranker. Keep ideal, scaled, quantized and corrected arrays with their hardware limits and global scale.

| Concept | Columns and exact interpretation | Priority |
| --- | --- | --- |
| Chain integrity | `min_bond`, `chain_conflict`, `stability_margin`. Minimum absolute internal coupling. For conflict, form each site's vector of local field and couplings summed by logical neighbour. Subtract the norm of the chain's summed vector from the sum of site norms, divide by total absolute internal bond strength, then average over nontrivial chains. Margin is the 10th percentile over nontrivial chain–context pairs of the lowest broken-state energy minus the lower aligned energy, in thermal units. | Conflict and margin yielded +7.15 and +8.24 pp. Margin needs state enumeration. |
| Hamiltonian preservation | `coefficient_fidelity`, `exchange_fidelity`. Project corrected fields and couplers onto aligned chains. Fit one positive common gain to logical coefficients by least squares and divide it out. Use negative relative L2 error for coefficients and negative relative RMS error of equal-MW exchange gaps over all uniform spectator signs. | Keep as distortion diagnostics. A very accurate proxy for exchange fidelity had little economic advantage. |
| Distinguishability | `scale`, `binding`, `rms_exchange_gap`, `thermal_preference`. Applied programming factor and binding limit. For each exchange take log(1 + β times RMS physical gap over uniform spectator signs), then average pairs. Preference averages sign(logical gap) times tanh(β × physical gap / 2) on probe states, omitting logical ties. | Scale and RMS gap yielded +4.46 and +5.98 pp. Pair swaps conserve net power and may violate other constraints. |
| Dynamic accessibility | `negative_barrier`, `log_initiation`, `log_completion`. Negative mean minimum peak above the worse endpoint over monotone single-site reversal paths. Also mean log probability of accepting the first random flip or completing the whole reversal in one random-order Metropolis sweep from the worse endpoint, with neighbours frozen. Use final β. | Diagnostic. Favoring lower barriers lost 6.09 pp. Actual annealing trajectories remain unobserved. |
| Resolution | `programmed_range`, `erased_l1`, `erased_share`, `sign_flips`. Max/min nonzero magnitude of corrected physical coefficients including bonds, sum of absolute logical coefficients erased after projection, that sum divided by h_l1 + j_l1, and count of sign reversals of surviving terms. | Controls for quantization. No preferred direction for range. |

Compare contact scores against observed alignment on held-out problems. For preservation, distinguishability and accessibility the references themselves are defined models. Report correlation with each reference separately from its ability to select good economic outcomes. Use the existing [EDA](eda.py) and [proxy study](proxy_study.py) conventions for replication. Save probe algorithm, seed, count, context type, β and eligible chain/pair counts. Share probe states across candidates of a problem. Expensive chain enumeration is optional. Mark unsupported lengths and missing exchanges explicitly, and keep those rows for other comparisons.

### 5. Reference values and labels

**Primary economic question.** At a fixed read budget, how often do we obtain a feasible dispatch, and how far is its best cost from the certified discrete optimum? Always show both. Use the within-1% event as a prespecified joint endpoint, alongside the full cost gaps.

| Columns | Definition per cycle unless indicated |
| --- | --- |
| `reference_status`, `optimum_eur_h`, `continuous_cost_eur_h`, `continuous_lower_bound_eur_h` | Problem-level discrete optimum at the given MW step and continuous feasible upper and lower bounds. Keep solver status and tolerance. Use certified discrete costs for optimum-based labels. |
| `precision_floor_pct` | 100 × (discrete optimum − continuous feasible cost) / absolute continuous feasible cost. Report the continuous bound width. This separates resolution loss from sampling loss. |
| `n_feasible`, `feasible_rate`, `batch_feasible` | Number of feasible reads, fraction of all reads and indicator of at least one feasible read. |
| `best_feasible_eur_h`, `gap_eur_h`, `gap_pct` | Minimum feasible cost, cost minus discrete optimum, and 100 × that difference / absolute discrete optimum. Null cost for failed batches. Undefined gap if no valid reference. Keep absolute gap for zero-cost references. |
| `n_optimal`, `n_within_1pct`, `batch_optimal`, `batch_1pct`, `batch_5pct` | Counts and batch hits at the stated cost thresholds. For a certified problem with no feasible reads these are zero. Keep raw feasible costs for other thresholds. |
| `economic_win` | Derived within the same problem, policy, budget, sampler, pool and seed. Compare against a uniform mapping including self. A feasible batch beats a failure, cheaper feasible cost wins and ties score ½. This relative label has fixed pool mean ½. It cannot measure between-problem difficulty or magnitude of savings. |
| `mean_broken`, `intact_rate`, `dispatch_break_mw`, `slack_break_rate`, `tie_rate` | Read-average broken fraction over all logical spins, fraction of fully intact reads, mean sum of absolute MW weights on broken generator bits per read, mean broken fraction on slack bits and mean tied fraction across all logical spins. Record per-chain break and tie counts. Broken MW measures exposure to broken generator bits. Compute actual dispatch errors separately. |
| `imbalance_abs_mw`, `max_overload_mw`, `bounds_ok`, `encoded_ok`, `logical_energy` | Per-read feasibility and energy diagnostics. Preserve raw decoded bit strings, broken IDs and line residuals. Record the decoded cost separately from feasible cost. |

Observed breaks, ties, feasibility, energies and costs are outcomes or diagnostics. Exclude them from all presampling feature sets. A regression conditioned on realized breaks answers a different question from the total advantage of choosing a mapping.

## How we would isolate effects

1. **Separate two denominators.** On raw batch feasibility, near-optimal hits and conditional cost gaps, report variation between problem/settings groups and within each group. For a fixed baseline, compare repeated mappings across matched seeds. Separate mapping variation, shared seed variation and residual mapping-by-seed plus sampling noise. Report repeatability of candidate means. Use the same pool and label for any comparison to predictive R².
2. **Measure prediction within a problem.** Compare controls alone, geometry, contact/assignment, programming and each physical feature family. Evaluate changes in held-out error when groups are added and removed. Show overlap and uncertainty. Shared predictive information prevents a unique causal percentage for each concept.
3. **Check interactions explicitly.** Prespecify contact contrast × logical size, single-link share × density, contact terms × strength, and exchange gap × MW step. Compare paired strengths on the same mappings. Within a problem, distinguish the effect of changing strength from a change in which mapping wins as strength changes. Also compare assignments on identical chain sets and reranking within each method. Hold formulation and sampler fixed for the primary claim.
4. **Protect the test set.** Keep related grids, shared graphs and repeated mappings together. Reserve genuinely unseen large grids. Preserve the existing baseline filter for comparability (≤1.25 times minimum qubits and ≤ minimum longest chain + 1, at least six candidates). Also report all valid mappings and missing pools. Give grids equal weight and resample whole grid groups for uncertainty.
5. **Test the actual decision.** At equal candidate and read budgets report feasibility, probability within 1%, paired EUR/h savings when both succeed, economic wins, qubits and scoring time. Compare uniform, compact, the two frozen terms separately and together, and the previous learned score. Check both large and small problems. A higher R² alone does not establish a better selector.

## Before the next generation run

First reconstruct the proposed views on the existing archive. Audit missingness, within-pool spread, redundancy, matched seed coverage and per-label reliability. Use that audit to allocate new runs to unseen large instances, thin comparison pools and paired settings where rankings may change. Extra seeds help noisy labels. Additional seeds on one grid cannot establish transfer to other grids. Decide exact sampling counts, control arms and storage settings in the generator discussion.
