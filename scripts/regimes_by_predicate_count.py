"""Table 5: the two evaluation regimes on the real schemas, by predicate count.

For each schema (WAMEX, ACYWA) and each of the six models, reports accuracy under
the controlled protocol and under the operational pipeline, overall and in four
predicate-count bands (1-2, 3-4, 5-6, 7+), plus the drop from the first band to
the last.

Inputs
  benchmarks/{schema}/{schema}/qa_pairs.json      predicate count = len(involved_filters)
  records/{schema}_controlled/{model}/{schema}.json
  records/{schema}_operational/run_*.json

Scoring is row-F1 over records the model answered (controlled: status == "ok"),
so both regimes share one metric. On ACYWA the first Gemini Flash operational run
produced parseable SQL for only 137/500 questions; the later single-model rerun is
used instead, and is the run reported in the paper.

Output: results/regimes_by_predicate_count.json

Usage:  python scripts/regimes_by_predicate_count.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "regimes_by_predicate_count.json"

CONTROLLED = {"GPT-4.1": "gpt-4.1-2025-04-14", "GPT-4.1-mini": "gpt-4.1-mini",
              "Sonnet 4.5": "claude-sonnet-4-5-20250929", "GPT-4o-mini": "gpt-4o-mini",
              "Haiku 4.5": "claude-haiku-4-5-20251001", "Gemini Flash": "gemini-2.5-flash"}
OPERATIONAL = {"GPT-4.1": "text2sql.openai41", "GPT-4.1-mini": "text2sql.gpt41mini",
               "Sonnet 4.5": "text2sql.anthropic45", "GPT-4o-mini": "text2sql.gpt4omini",
               "Haiku 4.5": "text2sql.haiku45", "Gemini Flash": "text2sql.gemini_flash"}
BANDS = [(1, 2), (3, 4), (5, 6), (7, 10**9)]

SCHEMAS = {
    "wamex": {"operational": "records/wamex_operational/run_20260705_183345.json"},
    "acywa": {"operational": "records/acywa_operational/run_20260705_225610.json",
              "rerun": ("text2sql.gemini_flash",
                        "records/acywa_operational/run_20260706_092514.json")},
}


def band_of(n: int) -> int:
    return next(i for i, (lo, hi) in enumerate(BANDS) if lo <= n <= hi)


def main() -> None:
    out: dict[str, list[dict]] = {}
    for schema, cfg in SCHEMAS.items():
        pairs = json.loads((ROOT / f"benchmarks/{schema}/{schema}/qa_pairs.json").read_text())["qa_pairs"]
        npred = {q["uid"]: len(q["involved_filters"]) for q in pairs}

        op = json.loads((ROOT / cfg["operational"]).read_text())["modes"]
        if "rerun" in cfg:
            mode, path = cfg["rerun"]
            op = dict(op)
            op[mode] = json.loads((ROOT / path).read_text())["modes"][mode]

        rows = []
        for label, ctrl_id in CONTROLLED.items():
            ctrl = json.loads((ROOT / f"records/{schema}_controlled/{ctrl_id}/{schema}.json").read_text())["records"]
            ctrl_ok = [r for r in ctrl if str(r["status"]) == "ok"]
            cb: dict[int, list[float]] = defaultdict(list)
            for r in ctrl_ok:
                cb[band_of(npred[r["uid"]])].append(float(r["row_f1"]))

            ob: dict[int, list[float]] = defaultdict(list)
            recs = op[OPERATIONAL[label]]
            for r in recs:
                ob[band_of(npred[r["uid"]])].append(r["row_f1"])

            ctrl_bins = [mean(cb[i]) for i in range(len(BANDS))]
            op_bins = [mean(ob[i]) for i in range(len(BANDS))]
            rows.append({
                "model": label,
                "ctrl_all": mean(float(r["row_f1"]) for r in ctrl_ok),
                "ctrl_bins": ctrl_bins,
                "ctrl_drop": ctrl_bins[0] / ctrl_bins[-1],
                "op_all": mean(r["row_f1"] for r in recs),
                "op_bins": op_bins,
                "op_drop": op_bins[0] / op_bins[-1],
                "n_ok_controlled": len(ctrl_ok),
            })
        rows.sort(key=lambda r: -r["op_all"])
        out[schema] = rows
        print(f"== {schema}  band sizes",
              [sum(1 for v in npred.values() if band_of(v) == i) for i in range(len(BANDS))])
        for r in rows:
            print(f"  {r['model']:13s} ctrl {r['ctrl_all']:.2f} ({r['ctrl_drop']:.1f}x) | "
                  f"op {r['op_all']:.2f} " + " ".join(f"{b:.2f}" for b in r["op_bins"]) +
                  f" ({r['op_drop']:.1f}x)")

    OUT.write_text(json.dumps({
        "bands": [f"{lo}-{hi}" if hi < 10**9 else f"{lo}+" for lo, hi in BANDS],
        "metric": "row-F1 over answered questions; controlled restricted to status == ok",
        "schemas": out,
    }, indent=2) + "\n")
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
