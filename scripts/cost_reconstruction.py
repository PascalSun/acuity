"""Reconstruct API cost estimates from released per-question records.

Token counts: prompt = schema DDL (capped 8000 chars) + question + fixed
template, output = predicted SQL; chars/4 token estimate. Generation side:
per accepted pair, one paraphrase + one judge call (gpt-4.1-mini) plus ~10%
retry. Prices: provider list prices as of July 2026, USD per 1M tokens.

Inputs
  records/{spider,bird}_natural/acuity_final/{model}/*.json   evaluation records
  benchmarks/{spider,bird}/*/generation_report.json           accepted pair counts

EXTERNAL DEPENDENCY (average schema-DDL size only): the avg_ddl_chars term is
measured from the upstream Spider / BIRD SQLite mirrors, which are NOT part of
this artifact (they are the original benchmark distributions). Point T2M_ROOT at
a checkout that holds them:

    T2M_ROOT=/path/to/mirrors python scripts/cost_reconstruction.py

If the mirrors are absent the script still runs and reports the cost model, but
falls back to the DDL sizes measured for the paper (see DDL_FALLBACK) and says
so; nothing else in the reconstruction depends on them.

Output: results/cost_reconstruction.json

Usage:  python scripts/cost_reconstruction.py
"""

import glob
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T2M_ROOT = Path(os.environ.get("T2M_ROOT", "/Users/pascal/DrSun/KAIA/Talk2Metadata"))
DDL_FALLBACK = {"spider": 1709.95, "bird": 2237.075}  # measured values used in the paper

PRICES = {  # (input, output) $/1M tokens, list prices 2026-07
    "gpt-4.1-2025-04-14": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.5-flash": (0.30, 2.50),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
}
TEMPLATE_CHARS = 400


def ddl_chars(bench):
    """Average capped DDL size over the first 40 mirrored databases.

    Requires the external Spider / BIRD SQLite mirrors under $T2M_ROOT; returns
    None when they are missing so the caller can degrade gracefully.
    """
    pats = {
        "spider": "data/spider/data/spider/hf_download/database/*/*.sqlite",
        "bird": "data/bird/hf_download/*/*_databases/*/*.sqlite",
    }
    files = sorted(glob.glob(str(T2M_ROOT / pats[bench])))[:40]
    if not files:
        return None
    tot, n = 0, 0
    for f in files:
        try:
            with sqlite3.connect(f"file:{f}?mode=ro", uri=True) as c:
                s = " ".join(r[0] or "" for r in c.execute(
                    "select sql from sqlite_master where type='table'"))
            tot += min(len(s), 8000)
            n += 1
        except Exception:
            pass
    if not n:
        return None
    return tot / n


dd = {b: ddl_chars(b) for b in ["spider", "bird"]}
missing = [b for b, v in dd.items() if v is None]
if missing:
    print(f"NOTE: Spider/BIRD SQLite mirrors not found under T2M_ROOT={T2M_ROOT} "
          f"for {missing}; using the DDL sizes measured for the paper. Set T2M_ROOT "
          f"to a checkout holding the upstream mirrors to recompute them.")
    dd = {b: (v if v is not None else DDL_FALLBACK[b]) for b, v in dd.items()}
out = {"prices_usd_per_1M": {m: list(p) for m, p in PRICES.items()},
       "avg_ddl_chars": dd, "eval": {}, "generation": {}}

# --- Evaluation side (academic natural sets) ---
tot_in = tot_out = tot_usd = 0.0
n_total = 0
for bench in ["spider", "bird"]:
    for mdir in glob.glob(str(ROOT / f"records/{bench}_natural/acuity_final") + "/*"):
        m = mdir.split("/")[-1]
        q = o = n = 0
        lat = 0.0
        for f in glob.glob(mdir + "/*.json"):
            for r in json.load(open(f))["records"]:
                n += 1
                q += len(r.get("question") or "")
                o += len(r.get("pred_sql") or "")
                lat += r.get("latency_s") or 0
        tin = ((dd[bench] + TEMPLATE_CHARS) * n + q) / 4
        tout = o / 4
        pi, po = PRICES[m]
        usd = tin / 1e6 * pi + tout / 1e6 * po
        out["eval"].setdefault(m, {"in_tok": 0, "out_tok": 0, "usd": 0, "n": 0, "latency_h": 0})
        e = out["eval"][m]
        e["in_tok"] += tin; e["out_tok"] += tout; e["usd"] += usd; e["n"] += n
        e["latency_h"] += lat / 3600
        tot_in += tin; tot_out += tout; tot_usd += usd; n_total += n

out["eval_totals"] = {"n": n_total, "in_Mtok": tot_in / 1e6, "out_Mtok": tot_out / 1e6,
                      "usd": tot_usd}
print(f"academic natural eval: n={n_total} in={tot_in/1e6:.1f}M out={tot_out/1e6:.2f}M ${tot_usd:.0f}")
for m, e in sorted(out["eval"].items()):
    print(f"  {m:38s} ${e['usd']:6.2f}  ({e['in_tok']/1e6:.2f}M in, {e['out_tok']/1e6:.3f}M out, {e['latency_h']:.1f}h serial)")

# --- Generation side: paraphrase + judge per accepted pair, gpt-4.1-mini ---
accepted = 0
for bench in ["spider", "bird"]:
    for f in glob.glob(str(ROOT / f"benchmarks/{bench}") + "/*/generation_report.json"):
        accepted += json.load(open(f)).get("realized_total") or 0
PARA_IN, PARA_OUT, JUDGE_IN, JUDGE_OUT, RETRY = 700, 60, 450, 40, 1.10
gin = accepted * (PARA_IN + JUDGE_IN) * RETRY
gout = accepted * (PARA_OUT + JUDGE_OUT) * RETRY
pi, po = PRICES["gpt-4.1-mini"]
gusd = gin / 1e6 * pi + gout / 1e6 * po
out["generation"] = {"accepted_pairs": accepted, "in_tok": gin, "out_tok": gout, "usd": gusd,
                     "assumptions": "700+450 in / 60+40 out tokens per pair, 10% retry, gpt-4.1-mini"}
print(f"generation: {accepted} pairs, {gin/1e6:.1f}M in / {gout/1e6:.2f}M out tokens, ${gusd:.2f}")
per500 = gusd / accepted * 500
print(f"  per 500-pair private benchmark: ${per500:.2f} generation")
out["per_500_pair_generation_usd"] = per500

dst = ROOT / "results" / "cost_reconstruction.json"
json.dump(out, open(dst, "w"), indent=1)
print("wrote", dst)
