"""Fit the difficulty surface reported in Result 2, with database-cluster intervals.

Input : results/surface_cells.json (built by scripts/build_surface_cells.py) — one
        row per question with its database, join pattern, predicate count and the
        mean correctness over the six evaluated models.
Output: results/difficulty_surface_fit.json

Three weighted least-squares fits over the (pattern x npred) cells:
  marginal_predicate : acc ~ npred
  marginal_join      : acc ~ njoin
  joint_interaction  : acc ~ njoin + (npred-1) + njoin*(npred-1)

Cells are weighted by the number of questions in them. Confidence intervals come
from a 1,000-replicate bootstrap that resamples DATABASES, not questions: the
6,461 questions come from 151 databases and are not independent within one, the
same reason the resolution analysis in scripts/e2_analyze.py clusters on databases.

Join pattern maps to a join count (0, 1p, 2p, 3p -> 0..3; 2i, 3i, 4i -> 2, 3, 4).

Usage:
    python scripts/build_surface_cells.py && python scripts/fit_difficulty_surface.py
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "surface_cells.json"
OUT = ROOT / "results" / "difficulty_surface_fit.json"

NPRED_CENTRE = 1          # predicate count is centred here; Eq. 1 forbids 0
PATTERN_JOINS = {"0": 0, "1p": 1, "2p": 2, "3p": 3, "2i": 2, "3i": 3, "4i": 4}
REPLICATES = 1000
SEED = 42


def cells_from(rows: list[dict]) -> tuple[np.ndarray, ...]:
    agg: dict[tuple[int, int], list[float]] = defaultdict(list)
    for r in rows:
        agg[(PATTERN_JOINS[r["pattern"]], r["npred"])].append(r["acc"])
    njoin, npred, acc, w = [], [], [], []
    for (j, p), vals in agg.items():
        njoin.append(j); npred.append(p)
        acc.append(sum(vals) / len(vals)); w.append(len(vals))
    return (np.array(njoin, float), np.array(npred, float),
            np.array(acc, float), np.array(w, float))


def wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    XtW = X.T * w
    return np.linalg.solve(XtW @ X, XtW @ y)


def design(njoin, npred, kind):
    ones = np.ones_like(njoin)
    if kind == "marginal_predicate":
        return np.column_stack([ones, npred]), ["intercept", "per_predicate"]
    if kind == "marginal_join":
        return np.column_stack([ones, njoin]), ["intercept", "per_join"]
    # centre the predicate axis at its minimum (Eq. 1 requires >= 1 predicate), so
    # the join coefficient is the join cost at the sparsest query the task admits,
    # not an extrapolation to the npred = 0 point the fragment excludes.
    npred_c = npred - NPRED_CENTRE
    return (np.column_stack([ones, njoin, npred_c, njoin * npred_c]),
            ["intercept", "per_join_at_one_predicate", "per_predicate", "per_join_per_predicate"])


def main() -> None:
    data = json.loads(SRC.read_text())
    rows = data["per_question"]
    by_db: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_db[r["db"]].append(r)
    dbs = sorted(by_db)
    rng = random.Random(SEED)

    fits: dict[str, dict] = {}
    for kind in ("marginal_predicate", "marginal_join", "joint_interaction"):
        njoin, npred, acc, w = cells_from(rows)
        X, names = design(njoin, npred, kind)
        point = wls(X, acc, w)

        draws = []
        for _ in range(REPLICATES):
            sample = [r for db in (rng.choice(dbs) for _ in dbs) for r in by_db[db]]
            bj, bp, ba, bw = cells_from(sample)
            BX, _ = design(bj, bp, kind)
            try:
                draws.append(wls(BX, ba, bw))
            except np.linalg.LinAlgError:
                continue
        draws = np.array(draws)

        fits[kind] = {
            name: {
                "coef_points": round(-100 * point[i], 2),      # accuracy points lost per unit
                "ci95_points": [round(-100 * np.percentile(draws[:, i], 97.5), 2),
                                round(-100 * np.percentile(draws[:, i], 2.5), 2)],
            }
            for i, name in enumerate(names)
        }

    OUT.write_text(json.dumps({
        "source": SRC.name,
        "questions": data["questions"],
        "databases": len(dbs),
        "replicates": REPLICATES,
        "seed": SEED,
        "note": "coef_points is accuracy points lost per added unit; intervals are "
                "percentile bootstrap over databases. Intercept rows are sign-flipped "
                "levels and are not used in the paper.",
        "fits": fits,
    }, indent=2) + "\n")
    for kind, f in fits.items():
        print(kind, {k: (v["coef_points"], v["ci95_points"]) for k, v in f.items() if k != "intercept"})
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
