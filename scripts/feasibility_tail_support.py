"""How many databases admit the taxonomy's boundary classes at their hub target.

Reads the full-scale generation reports (whose `requested_strategies` are exactly
the classes found feasible for that database's hub) and reports the share of
databases admitting 3-hop paths and 4-way intersections.

Usage:  python scripts/feasibility_tail_support.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "feasibility_tail_support.json"

out = {}
for bench in ("spider", "bird"):
    per = json.loads((ROOT / "results" / bench / "generation_report_summary.json").read_text()
                     if (ROOT / "results" / bench).exists()
                     else (ROOT / "results" / f"{bench}_fullscale" / "generation_report_summary.json").read_text())["per_db"]
    n = len(per)
    deep = sum(any(s.startswith("3p") for s in v["requested_strategies"].split(",")) for v in per)
    wide = sum(any(s.startswith("4i") for s in v["requested_strategies"].split(",")) for v in per)
    out[bench] = {"databases": n,
                  "admit_3hop_paths": deep, "admit_3hop_paths_pct": round(100 * deep / n, 1),
                  "admit_4way_intersections": wide, "admit_4way_intersections_pct": round(100 * wide / n, 1)}
    print(bench, out[bench])
OUT.write_text(json.dumps(out, indent=2) + "\n")
print("wrote", OUT)
