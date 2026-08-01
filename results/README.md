# results/ — the aggregated numbers behind every figure and table

Each file is the output of one analysis script in `scripts/` run over `records/` (per-question evaluations) or `benchmarks/` (released pairs). **Every number printed in the paper traces to exactly one file here**; when two files overlap, the one named below is canonical. Superseded runs live in `archive/` — nothing in the paper cites those.

## By paper element

| Paper element | Canonical file(s) | Produced by |
|---|---|---|
| **Table 2** — benchmark coverage / support / %0E / intersections | `benchmark_coverage.json` (use the `fixed_pred` variant; the `as_is` counts are what the setup paragraph quotes) | `scripts/build_fig1_data.py` |
| **Table 2** — memorization probe column | `contamination_probe_full.json` | probe module in `generator/` |
| **Table 3** — Spider/BIRD resolution rows | `e2_FINAL_spider.json`, `e2_FINAL_bird.json` (6 models), `e2_final_matched4.json` (matched 4-model rows), `e2_setsem_spider_std.json` + `e2_std_bird_rescored_full.json` (human rows) | `scripts/e2_analyze.py`, `scripts/e2_analyze_matched4.py` |
| **Table 5** — two regimes by predicate count | `regimes_by_predicate_count.json` (per-bin), `regimes_clean_final.json` (per-model means) | `scripts/regimes_by_predicate_count.py` |
| **Figure 1** — blind-spot map | `../figures/fig1_data.json` (frozen input; `build_fig1_data.py` regenerates the coverage side into `benchmark_coverage.json`), `../figures/fig1_private.json` (ACYWA-derived, unregenerable by design) | `scripts/make_fig1.py` |
| **Figure 2** — difficulty surface | `surface_pattern_x_npred{,_bird,_wamex,_acywa}.json` | `scripts/make_fig_surface.py` |
| **Figure 6** — quota shortfall audit | `spider_fullscale/`, `bird_fullscale/` (generation reports) | `scripts/summarize_generation_reports.py`, `scripts/make_fig5_quota.py` |
| **Figure 7** — per-class accuracy | `e2_FINAL_spider.json` (per_strategy block) | `scripts/make_fig3_lockstep.py` |
| **Figure 8** — dual-form dumbbell | `dualform_paired_table.json`, `dualform_certified_permodel.json`, `openweight_gap_analysis.json` | `scripts/dualform_certified_permodel.py`, `scripts/make_fig_dumbbell.py` |
| **Figure 9** — error taxonomy | `error_taxonomy.json` | `scripts/error_taxonomy.py`, `scripts/make_fig_errors.py` |
| **Figure 11** — regime traces | `regimes_clean_final.json` | `scripts/make_fig4_regimes.py` |
| **Result 1** — composition ablation | `quota_matched_ablation_spider.json` | `scripts/quota_matched_ablation.py` |
| **Result 1** — π_S reweighting sensitivity | `pis_sensitivity_spider.json` | `scripts/pis_sensitivity.py` |
| **Result 1** — BIRD size-confound subsample | `bird_power_subsample.json` | recompute via `scripts/e2_analyze.py` on n=425 draws |
| **Result 1** — CEJSQ-restricted human sets | `e2_std_cejsq_subset_{spider,bird}.json` | `scripts/e2_analyze.py` |
| **Result 1** — operational-protocol Spider check | `operational_spider.json` | `scripts/operational_spider.py` |
| **Result 2** — cell means + regression | `surface_cells.json` (**canonical for cell-level numbers**), `difficulty_surface_fit.json` (slopes/interaction/CIs) | `scripts/build_surface_cells.py`, `scripts/fit_difficulty_surface.py` |
| **Result 3** — few-shot / restatement remedies | `prompting_remedies_spider.json` | `scripts/prompting_remedies.py` |
| **Result 3** — outside-rewrite register control (n=709) | `register_control_scaled.json` | `scripts/register_control_scaled.py` |
| **Result 3** — open-weight pair (OmniSQL vs base) | `openweight_gap_analysis.json` | `scripts/openweight_gap_analysis.py` |
| **§2** — QATCH head-to-head | `qatch_headtohead.json` | `scripts/qatch_headtohead.py` |
| **§2** — SynSQL-2.5M coverage | `synsql_coverage.json` | `scripts/build_synsql_coverage.py` |
| **§3** — feasibility tail (3-hop / 4-branch shares) | `feasibility_tail_support.json` | `scripts/feasibility_tail_support.py` |
| **§7** — controlled-regime real-schema aggregates | `e2_FINAL_wamex.json`, `e2_FINAL_acywa.json`, `e2_realdb_{wamex,acywa}.json` | `scripts/e2_analyze.py` |
| **§7** — operational table + rank stability | `tab_difficulty_operational.json`, `rank_stability_realdb.json` | `scripts/tab_difficulty_operational.py`, `scripts/rank_stability_bootstrap.py` |
| **§7** — cost accounting ($0.34 / $2.90 / $56) | `cost_reconstruction.json` | `scripts/cost_reconstruction.py` |
| **§8 Threats** — judge cross-vendor check (95.4%) | `crossvendor_judge_spider.json` | `scripts/crossvendor_judge.py` |
| **§8 Threats** — naturalness (whole-distribution + matched + rewrite) | `naturalness_fixed.json`, `naturalness_rewrite.json`, `../annotation/nat2_results.json` | `scripts/eq_naturalness.py`, `scripts/naturalness_rewrite.py`, `scripts/score_naturalness_matched.py` |

## Gotchas

- **Two coverage variants.** `benchmark_coverage.json` holds both an `as_is` and a `fixed_pred` classification. Table 2's Cov./Supp./%0E/2i–4i statistics are all `fixed_pred` (Spider n=1,842, BIRD n=730); the setup paragraph's raw CEJSQ counts (3,273 / 795) are `as_is`. Recomputing entropy on the `as_is` counts gives 0.350, not the table's 0.397.
- **Two surface files.** `surface_cells.json` (6,461 questions, join-count × predicate-count) is canonical for Result 2's cell numbers and feeds the regression; `surface_pattern_x_npred*.json` is the per-pattern view drawn in Figure 2. Their overlapping cells differ by ±0.01 because the pattern axis bins differently.
- **Permutation near-duplicates.** 154 groups (165 redundant pairs, 1.6%) in Spider/BIRD are the same query with WHERE predicates in a different order — distinct SQL text and paraphrase, identical gold answers. The generator's dedup keys on SQL text, which is order-sensitive; effective distinct-query count is 10,434.
- **`row_f1` semantics** (controlled real-schema records): see the note in the top-level README — rescored 2026-08-01 from row-multiset to row-set F1; the old value is preserved per record as `row_f1_multiset`.
