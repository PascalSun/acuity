"""Regenerate the operational-regime per-tier table (tab:difficulty) from the
provenance runs, on the audited 500-pair sets.

Inputs
  benchmarks/{schema}/{schema}/qa_pairs.json      difficulty tier per uid
  records/{schema}_operational/run_*.json         per-mode row-F1 records

For ACYWA the later single-model rerun supersedes the first run's Gemini Flash
mode, which produced parseable SQL for only 137/500 questions.

Output: results/tab_difficulty_operational.json

Usage:  python scripts/tab_difficulty_operational.py
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNS = {
    "wamex": ["records/wamex_operational/run_20260705_183345.json"],
    "acywa": ["records/acywa_operational/run_20260705_225610.json",
              "records/acywa_operational/run_20260706_092514.json"],  # gemini_flash rerun supersedes
}
ORDER = ["easy", "medium", "hard", "expert"]

out = {}
for bench, runs in RUNS.items():
    qa = json.load(open(ROOT / f"benchmarks/{bench}/{bench}/qa_pairs.json"))["qa_pairs"]
    tiers = {p["uid"]: p.get("tier") for p in qa}
    merged = {}
    for run in runs:  # later runs supersede per mode
        d = json.load(open(ROOT / run))["modes"]
        for mode, recs in d.items():
            merged[mode] = (run, recs)
    out[bench] = {}
    for mode, (run, recs) in sorted(merged.items()):
        sub = [r for r in recs if r["uid"] in tiers]
        by = defaultdict(list)
        for r in sub:
            by[tiers[r["uid"]]].append(r.get("row_f1") or 0)
        row = {
            "run": Path(run).stem,
            "n": len(sub),
            "all": sum(v for vs in by.values() for v in vs) / len(sub),
            "tiers": {t: sum(by[t]) / len(by[t]) for t in ORDER if by[t]},
        }
        out[bench][mode] = row
        cells = " ".join(f"{t[:2].upper()}={row['tiers'][t]:.2f}" for t in ORDER if t in row["tiers"])
        print(f"{bench} {mode:28s} All={row['all']:.2f} {cells}  ({row['run']})")

dst = ROOT / "results" / "tab_difficulty_operational.json"
json.dump(out, open(dst, "w"), indent=1)
print("wrote", dst)
