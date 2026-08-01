# scripts/ — analysis, evaluation, and figure code

All scripts run from the **repository root** (paths inside are root-relative) and need only `records/`, `results/`, and `benchmarks/` unless marked **[API]** (calls a model endpoint) or **[DB]** (needs a live SQLite snapshot — Spider/BIRD mirrors, or the released WAMEX database).

## Run an evaluation

| Script | What it does |
|---|---|
| `e2_resolution_eval.py` **[API]** | The evaluation driver: schema DDL + question + output columns → SQL → execute → score. Any OpenAI-compatible endpoint. |
| `e2_resolution_eval_retry.py` **[API]** | Same, hardened with retries (Anthropic 529s). |
| `operational_spider.py` **[API]** | The Section-7 operational protocol adapted to Spider (compact schema, JSON {thought,sql}, `TOP_K=5`). |
| `e2_build_standard_sets.py` | Samples the human Spider/BIRD comparison sets. |
| `spider_batch_qa.py` **[DB]** | Batch benchmark generation over the Spider mirror. |

## Score / re-score stored records (offline)

| Script | What it does |
|---|---|
| `e2_rescore_setex.py` **[DB]** | Re-scores the 0/1 `correct` verdict under set semantics (fan-out duplicates ignored; old value kept as `correct_multiset`). |
| `e2_rescore_rowf1.py` **[DB]** | Adds per-record `row_f1` over **result-row sets** (same construct as the operational harness's key-set F1). Rescored 2026-08-01 from multisets — old value kept as `row_f1_multiset`; `--force` re-scores records that already carry a value. |
| `e2_analyze.py` | Aggregates records → spread / ceiling / separable pairs (database-cluster bootstrap + Benjamini–Hochberg). Backs Table 3. |
| `e2_analyze_matched4.py` | The matched 4-model rows of Table 3. |

## Paper analyses (offline, one script per result)

| Script | Paper element |
|---|---|
| `build_fig1_data.py` | Table 2 coverage + Figure 1 data |
| `e2_contamination_probe.py` **[API]** | Table 2 memorization column |
| `build_surface_cells.py`, `fit_difficulty_surface.py` | Result 2 cells + regression |
| `quota_matched_ablation.py`, `pis_sensitivity.py` | Result 1 composition controls |
| `dualform_certified_permodel.py` | Result 3 certified-subset gaps |
| `prompting_remedies.py` **[API]** | Result 3 few-shot / restatement |
| `register_control_scaled.py`, `rewrite_register_scaled.py` **[API]**, `rewrite_htier_set.py` **[API]**, `run_rewrite_scaled_eval.sh` | Result 3 outside-rewrite control (n=709) |
| `openweight_gap_analysis.py` | Result 3 OmniSQL-7B vs Qwen2.5-Coder-7B |
| `error_taxonomy.py` | Figure 9 failure modes (gold-vs-pred SQL diff) |
| `qatch_generate.py` **[API]**, `qatch_build_set.py`, `qatch_generate_fixups.py`, `qatch_headtohead.py` | §2 QATCH comparison |
| `build_synsql_coverage.py` | §2 SynSQL-2.5M coverage |
| `feasibility_tail_support.py` | §3 taxonomy cut justification |
| `regimes_by_predicate_count.py`, `tab_difficulty_operational.py` | Table 5 |
| `rank_stability_bootstrap.py` | §7 rank stability (10k paired bootstrap) |
| `cost_reconstruction.py` | §7 cost figures |
| `crossvendor_judge.py` **[API]** | §8 judge cross-vendor check |
| `eq_naturalness.py` **[API]**, `naturalness_rewrite.py` **[API]**, `score_naturalness_matched.py` | §8 naturalness studies |
| `bertscore_compare.py` | §6 question-fluency BERTScore |

## Figures

`make_fig1.py` (blind-spot map) · `make_fig_surface.py` / `make_fig_surface2d.py` (Figure 2) · `make_fig5_quota.py` (Figure 6) · `make_fig3_lockstep.py` (Figure 7) · `make_fig_dumbbell.py` (Figure 8) · `make_fig_errors.py` (Figure 9) · `make_fig4_regimes.py` (Figure 11). Output lands in `figures/`.

## Human-annotation studies (§8)

`build_annotation_v2.py` builds the blinded page with planted negatives; `score_annotation_v2.py` scores it (κ=0.975 / public subset κ=0.971); `score_human_annotation.py` and `score_naturalness_matched.py` score the naturalness rounds. Samples, keys, and raw annotator files are in `annotation/`.

## One-off data repairs (kept for provenance)

`add_canonical_questions.py` (dual-form backfill) · `fix_branch_verbalization.py` (Rule-F re-realization of 627 under-verbalized questions) · `fix_wamex_dates.py` · `summarize_generation_reports.py` / `plot_generation_report_summary.py` (generation-report rollups) · `benchmark_retrieval_eval.py`, `verify_tpch_coverage.py`, `e3_phrasing_control.py` (early E3 control; superseded by the register studies).
