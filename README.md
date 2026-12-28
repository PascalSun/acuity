# Acuity — Artifact

Code, benchmark data, and evaluation records for the **Acuity** paper.

Acuity turns any relational schema into an annotation-free, coverage-calibrated Text-to-SQL benchmark for the conjunctive filter–join (record-localization) workload: it derives schema-feasible structure classes from FK topology, apportions per-class quotas, synthesizes execution-verified SQL by anchor-row sampling, and releases every pair in dual form (a provably faithful canonical question + a gate-certified natural paraphrase).

## Find what you need

| You want to … | Go to |
|---|---|
| **Use the benchmark data** (10,599 dual-form pairs, 220 databases) | [`benchmarks/`](#the-benchmarks) — pair format below |
| **Check a number printed in the paper** | [`results/README.md`](results/README.md) — every table/figure mapped to its canonical file and script |
| **Re-run or extend an analysis** | [`scripts/README.md`](scripts/README.md) — every script indexed by purpose, offline/API/DB flagged |
| **Audit the raw model answers** (156,597 per-question evaluations) | [`records/`](#the-records) |
| **Run Acuity on your own database** | [Quickstart](#quickstart) |
| **Reproduce the Section-7 real-schema study end-to-end** | [WAMEX database release](#data-availability) |
| **Check the human-annotation studies** (κ=0.975, naturalness) | `annotation/`; reproduce the public-subset κ with `python scripts/score_annotation_v2.py annotation/raw_faith_v2_human1.json` |

Superseded experiment runs are preserved in [`results/archive/`](results/archive/README.md) — nothing in the paper cites them.

## Layout

| Directory | Contents |
|---|---|
| `generator/` | Generator + evaluation-harness source (`talk2metadata` Python package) |
| `benchmarks/` | Released dual-form pairs: Spider (6,599, 151 DBs), BIRD (3,000, 67 DBs), WAMEX (500), ACYWA (500) |
| `records/` | Per-question model evaluations, one directory per experiment arm (`spider_natural/`, `spider_canonical/`, `spider_standard/` = human sets, `wamex_controlled/`, `wamex_operational/`, …) |
| `results/` | Aggregated analysis JSONs — the direct backing of every printed number ([index](results/README.md)) |
| `scripts/` | Analysis, evaluation, and figure code ([index](scripts/README.md)) |
| `figures/` | Figure PDFs + their data files |
| `prompts/` | The three prompts, verbatim: evaluation, paraphraser, faithfulness judge |
| `annotation/` | Human-annotation samples, keys, raw annotator files |

## The benchmarks

Each database directory holds a `qa_pairs.json`. One pair:

```json
{
  "uid": "d28e33a8-…",
  "question":            "Which stadium has the name Forthbank Stadium?",
  "canonical_question":  "Which stadium entities with name equal to 'Forthbank Stadium'?",
  "sql":                 "SELECT stadium.stadium_id FROM stadium WHERE stadium.name = 'Forthbank Stadium'",
  "answer_row_ids":      [5],
  "answer_table":        "stadium",
  "answer_id_column":    "stadium_id",
  "strategy":            "0E",
  "tier":                "easy",
  "involved_tables":     "…", "involved_columns": "…", "involved_filters": "…", "involved_values": "…"
}
```

`strategy` is the structure class (join pattern `0/1p/2p/3p/2i/3i/4i` × tier `E/M/H`); `answer_row_ids` is the execution-verified gold key set (Gate 1); `question` is the LLM paraphrase certified by Gate 2, `canonical_question` the deterministic template rendering. Aggregate files: `benchmarks/{spider,bird}/all_qa_pairs.json`. Some mirror directories are present but empty: 8 Spider + 8 BIRD databases were unresolvable (missing sqlite, 500 MB cap, loader defects) and 7 + 5 yielded zero pairs under the feasibility gate — the paper's 151/67 counts are the non-empty ones, and the exclusions are itemized in `results/{spider,bird}_fullscale/`.

## The records

One directory per experiment arm; inside, one JSON per (model, database) with a header (`db_id`, `model`, `n`, `accuracy`, `evaluated_at`) and a `records` list. Every record carries `uid`, `question`, `gold_sql`, `pred_sql`, `status`, `strategy`; scoring fields vary by arm — `correct` (set-semantics 0/1, with the pre-fix value as `correct_multiset` where rescored), and `row_f1` on the real-schema and operational arms. Exception: the three `{wamex,acywa}_operational/run_*.json` files are one file per *run* holding all six models under a `modes` key, with per-record `row_f1` and no file-level header. The arms:

`spider_standard/`, `bird_standard/` (human sets, 4 models) · `spider_natural/`, `bird_natural/` (6 models) · `spider_canonical/`, `bird_canonical/` (5 models) · `spider_openweight/` (OmniSQL-7B + Qwen2.5-Coder-7B) · `spider_fewshot/`, `spider_rewrite_scaled/`, `spider_qatch/`, `spider_operational/` · `wamex_controlled/`, `acywa_controlled/`, `wamex_operational/`, `acywa_operational/`.

> **Metric note (2026-08-01).** In the `{wamex,acywa}_controlled` records, `row_f1` is scored over **result-row sets**, matching the operational harness's key-set F1 so Table 5's two regimes share one metric. Earlier snapshots of this repository scored it over row *multisets*, which penalized models that correctly wrote `DISTINCT`/`EXISTS` against fan-out joins (the same defect `e2_rescore_setex.py` had already fixed for the 0/1 `correct` field). Each rescored record keeps its old value as `row_f1_multiset`. ACYWA's values are unchanged by construction (its key has no fan-out); WAMEX's controlled means moved from 0.58–0.73 to 0.77–0.79.

## Models

| Alias in paper | Identifier called |
|---|---|
| GPT-4.1 | `gpt-4.1-2025-04-14` (dated snapshot) |
| Claude Sonnet 4.5 | `claude-sonnet-4-5-20250929` (dated snapshot) |
| Claude Haiku 4.5 | `claude-haiku-4-5-20251001` (dated snapshot) |
| Gemini 2.5 Flash | `gemini-2.5-flash` (provider-current alias) |
| GPT-4.1-mini | `gpt-4.1-mini` (alias) |
| GPT-4o-mini | `gpt-4o-mini` (alias) |
| OmniSQL-7B | `seeklhy/OmniSQL-7B` (open weights, served via TGI; record headers show the endpoint tag `omnisql-7b`) |
| Qwen2.5-Coder-7B | `Qwen/Qwen2.5-Coder-7B-Instruct` (open weights, served via TGI; endpoint tag `qwencoder-7b`) |

Evaluations ran 2026-07-04 to 2026-07-17; per-file `evaluated_at` timestamps ship in every per-(model, database) file header. All evaluation and judge calls are made at temperature 0 (hardcoded at each driver's call site) under the fixed templates in `prompts/`.

## What is reproducible without any API key

- **Aggregated numbers** — the tables and figures recompute offline from `records/` + `benchmarks/` via the scripts in the [results index](results/README.md). One command checks all of it: `./run_all.sh` recomputes every offline result and figure and diffs against the tracked files (verify mode; `--write` regenerates in place). Two long-running analyses are listed at the end of its output to run individually. Three exceptions need external corpora rather than an API key: the Table 2 coverage/Figure 1 classification (Spider/BIRD/SParC/WikiSQL mirrors), the SynSQL coverage point (its 9 GB corpus), and BERTScore — flagged `[EXT]` in the scripts index.
- **Gold answers** — Gate-1 re-execution and both Section-7 regimes replay against the released WAMEX database; Spider/BIRD replay against their public mirrors.
- **Not frozen**: re-*generating* a benchmark or re-*querying* a model calls an LLM, so paraphrases and predictions vary with the provider; the SQL-synthesis side is seeded and deterministic given the database.

## Quickstart

```bash
pip install -e generator/                 # the generator + harness package
pip install -r requirements-analysis.txt  # numpy/scipy/matplotlib for scripts/

# once per working directory: fetch Spider's schemas and analyse them (writes data/spider/)
python -m talk2metadata.cli analysis spider analyze

# regenerate a benchmark for a Spider database (seeded, deterministic SQL side)
python -m talk2metadata.cli analysis spider generate-qa \
  --db-dir <spider sqlite dir> --mode flexbench --pairs-per-db 50

# evaluate any OpenAI-compatible model on a released set
python scripts/e2_resolution_eval.py \
  --benchmark spider --set-dir benchmarks/spider --set-name myrun \
  --db-dir <spider sqlite dir> \
  --models "openai:MODEL" --base-url <endpoint>/v1 --output-dir out/

# aggregate: spread / ceiling / separable pairs (cluster bootstrap + BH)
python scripts/e2_analyze.py --input out/ --benchmark spider
```

## Data availability

**WAMEX ships in full**: the complete SQLite snapshot (115,174-row `wamex_reports` hub + 8 satellite tables, 407 MB / 69 MB compressed) is attached to the [`wamex-db-v1` release](https://github.com/PascalSun/acuity/releases/tag/wamex-db-v1) — decompress with `zstd -d`, SHA-256 in the release notes. With it, WAMEX benchmark generation, Gate 1 re-execution, and both evaluation regimes (Section 7) are reproducible end-to-end:

```bash
gh release download wamex-db-v1 --repo PascalSun/acuity && zstd -d wamex.sqlite.zst
mkdir -p data/wamex/db && mv wamex.sqlite data/wamex/db/text2sql.db
python -m talk2metadata.cli qa generate --config configs/wamex.yml
```

(`configs/wamex.yml` is the run config the released WAMEX benchmark was generated with, shipped verbatim apart from a pointer to the release asset.)

**ACYWA** is held under a government data-sharing agreement covering child-and-youth wellbeing statistics and cannot be redistributed. What its released pairs and records expose, precisely: question text and SQL embed individual cell values from the schema's *catalogue-metadata* columns (`Metadata` zone/sex/source/collection year/min–max indicator bounds, `Theme` names, `Age` ranges, `Reference` custodians — the descriptive index of published statistics, not individual-level records), the same literals appear structured in `involved_filters`/`involved_values`, and gold answers are opaque primary keys. No table dumps or full rows ship, and row identifiers in the operational records are one-way digests (see the file-level `id_hashing` note), so model-executed queries cannot extend the exposure beyond the released pairs. The 19 ACYWA pairs of the faithfulness audit are likewise withheld (their questions embed real cell values); the public subset (Spider+BIRD+WAMEX, n=106) reproduces the result — `scripts/score_annotation_v2.py` gives κ=0.971, 21/21 planted negatives caught, 84/85 specificity.

## License

Code: MIT. Released benchmark data and per-question records: CC BY 4.0.
