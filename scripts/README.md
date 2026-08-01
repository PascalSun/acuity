# scripts/ — analysis, evaluation, and figure code

All scripts run from the **repository root** (paths inside are root-relative) and need only `records/`, `results/`, and `benchmarks/` unless marked **[API]** (calls a model endpoint), **[DB]** (needs a live SQLite snapshot — Spider/BIRD mirrors, or the released WAMEX database), or **[EXT]** (needs external corpora that do not ship here — the Spider/BIRD/SParC/WikiSQL question files, HF datasets, or the 9 GB SynSQL dump — located via the `T2M_ROOT` env var). Dependencies: `pip install -r ../requirements-analysis.txt`. `../run_all.sh` runs every offline analysis + figure script and diffs the outputs against the tracked results.

## Run an evaluation

| Script | What it does |
|---|---|
| `e2_resolution_eval.py` **[API]** | The evaluation driver: schema DDL + question + output columns → SQL → execute → score. Any OpenAI-compatible endpoint. |
| `e2_resolution_eval_retry.py` **[API]** | Same, hardened with retries (Anthropic 529s). |
| `operational_spider.py` **[API]** | The Section-7 operational protocol adapted to Spider (compact schema, JSON {thought,sql}, `TOP_K=5`). |
| `e2_build_standard_sets.py` **[EXT]** | Samples the human Spider/BIRD comparison sets from the mirror question files. |
| `spider_batch_qa.py` **[DB]** | Batch benchmark generation over the Spider mirror. |

## Score / re-score stored records (offline)

| Script | What it does |
|---|---|
| `e2_rescore_setex.py` **[DB]** | Re-scores the 0/1 `correct` verdict under set semantics (fan-out duplicates ignored; old value kept as `correct_multiset`). |
| `e2_rescore_rowf1.py` **[DB]** | Adds per-record `row_f1` over **result-row sets** (same construct as the operational harness's key-set F1). Rescored 2026-08-01 from multisets — old value kept as `row_f1_multiset`; `--force` re-scores records that already carry a value. |
| `e2_analyze.py` | Aggregates records → spread / ceiling / separable pairs (database-cluster bootstrap + Benjamini–Hochberg). Backs Table 3. Point `--input` at the **arm directory** (e.g. `records/spider_natural`), not the model subdirectory; exits non-zero if no shards are found. |
| `e2_analyze_matched4.py` | The matched 4-model rows of Table 3. |

## Paper analyses (offline, one script per result)

| Script | Paper element |
|---|---|
| `build_fig1_data.py` **[EXT]** | Table 2 coverage + Figure 1 data (classifies the human benchmarks' own question files) |
| `e2_contamination_probe.py` **[API]** | Table 2 memorization column |
| `build_surface_cells.py`, `fit_difficulty_surface.py` | Result 2 cells + regression |
| `quota_matched_ablation.py`, `pis_sensitivity.py` | Result 1 composition controls |
| `dualform_certified_permodel.py` | Result 3 certified-subset gaps |
| `prompting_remedies.py` | Result 3 few-shot / restatement (offline aggregation of `records/spider_fewshot`) |
| `register_control_scaled.py`, `rewrite_register_scaled.py` **[API]**, `rewrite_htier_set.py` **[API]**, `run_rewrite_scaled_eval.sh` | Result 3 outside-rewrite control (n=709) |
| `openweight_gap_analysis.py` | Result 3 OmniSQL-7B vs Qwen2.5-Coder-7B |
| `error_taxonomy.py` | Figure 9 failure modes (gold-vs-pred SQL diff) |
| `qatch_generate.py` **[DB]**, `qatch_build_set.py` **[DB]**, `qatch_generate_fixups.py` **[DB]**, `qatch_headtohead.py` | §2 QATCH comparison |
| `build_synsql_coverage.py` **[EXT]** | §2 SynSQL-2.5M coverage (9 GB SynSQL corpus) |
| `feasibility_tail_support.py` | §3 taxonomy cut justification |
| `regimes_by_predicate_count.py`, `tab_difficulty_operational.py` | Table 5 |
| `rank_stability_bootstrap.py` | §7 rank stability (10k paired bootstrap) |
| `cost_reconstruction.py` | §7 cost figures (token counts from `records/`; DDL lengths need the Spider/BIRD mirrors under `T2M_ROOT` and fall back to measured constants without them) |
| `crossvendor_judge.py` **[API]** | §8 judge cross-vendor check |
| `eq_naturalness.py` **[API]**, `naturalness_rewrite.py` **[API]**, `score_naturalness_matched.py` | §8 naturalness studies |
| `bertscore_compare.py` **[EXT]** | §6 question-fluency BERTScore (HF model download) |

## Figures

`make_fig1.py` (blind-spot map) · `make_fig_surface.py` / `make_fig_surface2d.py` (Figure 2) · `make_fig5_quota.py` (Figure 6) · `make_fig3_lockstep.py` (Figure 7) · `make_fig_dumbbell.py` (Figure 8) · `make_fig_errors.py` (Figure 9) · `make_fig4_regimes.py` (Figure 11). Output lands in `figures/`.

## Human-annotation studies (§8)

`build_annotation_v2.py` **[EXT]** builds the blinded page with planted negatives; `score_annotation_v2.py` scores it — `python scripts/score_annotation_v2.py annotation/raw_faith_v2_human1.json` reproduces the public-subset κ=0.971 (the paper's κ=0.975 includes 19 withheld ACYWA pairs); `score_human_annotation.py` and `score_naturalness_matched.py` score the naturalness rounds. Samples, keys, and raw annotator files are in `annotation/`.

## One-off data repairs (kept for provenance)

`add_canonical_questions.py` (dual-form backfill) · `fix_branch_verbalization.py` (Rule-F re-realization of 627 under-verbalized questions) · `fix_wamex_dates.py` · `summarize_generation_reports.py` **[EXT]** / `plot_generation_report_summary.py` (generation-report rollups) · `benchmark_retrieval_eval.py`, `verify_tpch_coverage.py`, `e3_phrasing_control.py` (early E3 control; superseded by the register studies).
