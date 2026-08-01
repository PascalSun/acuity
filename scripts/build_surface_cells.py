"""Rebuild the difficulty-surface cells from per-question records.

Cell = (join pattern, number of filter predicates). Value = mean correctness over
the six evaluated models, restricted to questions every model answered (status ok),
which is the population Table 3 uses.

Predicate count is len(involved_filters) from the released QA pairs; join count is
taken from the pattern label (0, 1p, 2p, 3p -> 0..3; 2i, 3i, 4i -> 2, 3, 4).

Outputs results/surface_cells.json:
  cells:   {"<pattern>|<npred>": {"acc":…, "n":…}}          (npred capped at 7 = "7 or more")
  per_question: [{"db":…, "pattern":…, "npred":…, "acc":…}] (acc = mean over models)

Usage:
    python scripts/build_surface_cells.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "records" / "spider_natural" / "acuity_final"
BENCH = ROOT / "benchmarks" / "spider"
OUT = ROOT / "results" / "surface_cells.json"

NPRED_CAP = 7


def load_question_meta() -> dict[str, tuple[str, str, int]]:
    """uid -> (db, pattern, npred)."""
    meta: dict[str, tuple[str, str, int]] = {}
    for path in sorted(BENCH.glob("*/qa_pairs.json")):
        db = path.parent.name
        for q in json.loads(path.read_text())["qa_pairs"]:
            pattern = q["strategy"][:-1]          # strip the E/M/H filter tier
            meta[q["uid"]] = (db, pattern, len(q["involved_filters"]))
    return meta


def load_model_verdicts() -> dict[str, dict[str, float]]:
    """uid -> {model: 1.0/0.0}, over records with status ok."""
    verdicts: dict[str, dict[str, float]] = defaultdict(dict)
    for model_dir in sorted(p for p in RECORDS.iterdir() if p.is_dir()):
        for path in sorted(model_dir.glob("*.json")):
            for r in json.loads(path.read_text())["records"]:
                if str(r.get("status")) != "ok":
                    continue
                verdicts[r["uid"]][model_dir.name] = 1.0 if str(r["correct"]) == "True" else 0.0
    return verdicts


def main() -> None:
    meta = load_question_meta()
    verdicts = load_model_verdicts()
    n_models = max(len(v) for v in verdicts.values())

    per_question = []
    for uid, by_model in verdicts.items():
        if len(by_model) != n_models or uid not in meta:
            continue                                    # answered by every model only
        db, pattern, npred = meta[uid]
        per_question.append({
            "db": db,
            "pattern": pattern,
            "npred": min(npred, NPRED_CAP),
            "acc": sum(by_model.values()) / n_models,
        })

    cells: dict[str, dict] = defaultdict(lambda: {"acc": 0.0, "n": 0})
    for q in per_question:
        c = cells[f"{q['pattern']}|{q['npred']}"]
        c["acc"] += q["acc"]
        c["n"] += 1
    for c in cells.values():
        c["acc"] /= c["n"]

    OUT.write_text(json.dumps({
        "models": n_models,
        "questions": len(per_question),
        "npred_cap": NPRED_CAP,
        "note": f"npred {NPRED_CAP} means '{NPRED_CAP} or more'; acc is the mean over "
                f"{n_models} models on questions all of them answered",
        "cells": dict(sorted(cells.items())),
        "per_question": per_question,
    }, indent=1) + "\n")
    print(f"{len(per_question)} questions over {len({q['db'] for q in per_question})} databases, "
          f"{len(cells)} cells -> {OUT}")


if __name__ == "__main__":
    main()
