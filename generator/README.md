# talk2metadata — the Acuity generator and evaluation harness

The Python package behind the Acuity artifact: schema ingestion and FK-graph analysis, feasibility-gated structure classes, quota apportionment, anchor-row SQL synthesis with Gate-1 execution verification, dual-form question realization with Gate-2 faithfulness checks, and the retrieval/evaluation harness used for the operational regime.

Install from the artifact root:

```bash
pip install -e generator/
```

Entry point: `python -m talk2metadata.cli --help`. Benchmark generation for an arbitrary database is driven by a run config: `python -m talk2metadata.cli qa generate --config <config.yml>` (see `configs/wamex.yml` at the artifact root for the config used to build the released WAMEX benchmark). Academic-mirror generation has dedicated subcommands, e.g. `python -m talk2metadata.cli analysis spider generate-qa --db-dir <spider sqlite dir> --mode flexbench --pairs-per-db 50`.

See the artifact's top-level README for the full map of benchmarks, records, results, and scripts.
