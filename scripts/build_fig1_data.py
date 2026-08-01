"""Recompute the human-benchmark structural-coverage numbers (Table 2 / Figure 1).

Regenerates, from the source datasets, the per-benchmark realized distribution
over the 21-class taxonomy (7 join patterns x 3 filter tiers), the normalized
Shannon-entropy coverage, the class support, the single-table-easy (0E) share
and the intersection (2i/3i/4i) share, for Spider, SParC, WikiSQL and BIRD.

This replaces the missing `fig1_data.json` / `fig1_private.json` inputs of
scripts/make_fig1.py and scripts/make_fig3_lockstep.py for the *benchmark*
block (the model-accuracy block comes from the e2_* result files, not here).

Classifier: talk2metadata.analysis.spider.schema_aware_query_analyzer
            .SchemaAwareQueryAnalyzer (falls back to SpiderQueryAnalyzer when a
            benchmark has no FK schemas, i.e. WikiSQL).

Three predicate-counting variants are reported for every benchmark:

  as_is         the classifier exactly as used for the paper: predicate count =
                (# AND tokens in the WHERE body) + 1, and 0 when there is no
                WHERE clause at all.  Zero-predicate queries are KEPT.
  no_zero_pred  same counting, but queries with no WHERE clause are dropped,
                as Eq. 1 requires a conjunction of at least one comparison.
  fixed_pred    top-level AND splitting, `BETWEEN a AND b` counted as ONE
                predicate, and equi-join conditions written in the WHERE clause
                not counted as filters; zero-predicate queries dropped.

Deterministic: no sampling, no RNG, whole datasets.

Usage:
    python scripts/build_fig1_data.py [--out results/benchmark_coverage.json]

Data sources (all local / HF cache, offline-safe):
    Spider   $T2M/data/spider/train_spider.json + dev.json   (8,034 queries)
             schemas: $T2M/data/spider/tables.json
    SParC    HF  AayushShah/SQL_SparC_Dataset_With_Schema  split=train (3,456)
             schemas: Spider tables.json (same databases)
    WikiSQL  HF  kaxap/pg-wikiSQL-sql-instructions-80k  train+validation+test
             (80,594); no schemas -- single-table by construction
    BIRD     HF  micpst/bird  split=dev  (1,534)
             schemas: $T2M/data/bird/tables.json
where $T2M = /Users/pascal/DrSun/KAIA/Talk2Metadata
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Locate the generator package (vendored under generator/) and the data root.
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "generator"))

T2M = Path(os.environ.get("T2M_ROOT", "/Users/pascal/DrSun/KAIA/Talk2Metadata"))
DATA = T2M / "data"

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from talk2metadata.analysis.spider.query_analyzer import (  # noqa: E402
    SpiderQueryAnalyzer,
)
from talk2metadata.analysis.spider.schema_aware_query_analyzer import (  # noqa: E402
    SchemaAwareQueryAnalyzer,
)

# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
PATTERNS = ["0", "1p", "2p", "2i", "3p", "3i", "4i"]  # display order (as in fig3)
TIERS = ["E", "M", "H"]
CLASSES = [f"{p}{t}" for p in PATTERNS for t in TIERS]
assert len(CLASSES) == 21


def tier(n_pred: int) -> str:
    if n_pred <= 2:
        return "E"
    if n_pred <= 5:
        return "M"
    return "H"


def coverage(dist: dict[str, int], n_classes: int = 21) -> float:
    """Normalized Shannon entropy of the realized class distribution."""
    tot = sum(dist.values())
    if tot == 0:
        return 0.0
    h = 0.0
    for v in dist.values():
        if v > 0:
            p = v / tot
            h -= p * math.log(p)
    return h / math.log(n_classes)


# ---------------------------------------------------------------------------
# Corrected predicate counting
# ---------------------------------------------------------------------------
_WHERE_BODY = re.compile(
    r"\bWHERE\b(.+?)(?:\bORDER\b|\bLIMIT\b|\bGROUP\b|$)", re.IGNORECASE | re.DOTALL
)
# a column reference like  T1.col  /  `tbl`.`col`  /  tbl.col
_COLREF = re.compile(r'^[`"\[]?\w+[`"\]]?\s*\.\s*[`"\[]?\w+[`"\]]?$')


def where_body(sql: str) -> str | None:
    m = _WHERE_BODY.search(sql)
    return m.group(1).strip() if m else None


def split_top_level_and(body: str) -> list[str]:
    """Split a WHERE body on AND tokens that are not inside parentheses."""
    parts, depth, cur, i, n = [], 0, [], 0, len(body)
    while i < n:
        ch = body[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if (
            depth == 0
            and (ch in "aA")
            and body[i : i + 3].upper() == "AND"
            and (i == 0 or not body[i - 1].isalnum() and body[i - 1] != "_")
            and (i + 3 >= n or not body[i + 3].isalnum() and body[i + 3] != "_")
        ):
            parts.append("".join(cur))
            cur = []
            i += 3
            continue
        cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def corrected_predicates(sql: str) -> tuple[int, bool, bool]:
    """Return (n_filter_predicates, had_between, had_join_pred_in_where)."""
    body = where_body(sql)
    if not body:
        return 0, False, False
    parts = split_top_level_and(body)

    # merge BETWEEN a AND b  ->  one predicate
    merged: list[str] = []
    had_between = False
    skip = False
    for idx, p in enumerate(parts):
        if skip:
            skip = False
            continue
        if re.search(r"\bBETWEEN\b", p, re.IGNORECASE) and not re.search(
            r"\bBETWEEN\b.+\S+\s+AND\s+\S+", p, re.IGNORECASE
        ):
            had_between = True
            if idx + 1 < len(parts):
                merged.append(p + " AND " + parts[idx + 1])
                skip = True
                continue
        merged.append(p)

    # drop equi-join conditions (column = column) written in the WHERE clause
    kept, had_join = [], False
    for p in merged:
        m = re.match(r"^(.+?)\s*=\s*(.+)$", p)
        if m and _COLREF.match(m.group(1).strip()) and _COLREF.match(m.group(2).strip()):
            had_join = True
            continue
        kept.append(p)
    return len(kept), had_between, had_join


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------
def load_spider() -> tuple[list[dict], list[dict], list[str]]:
    files = [DATA / "spider" / "train_spider.json", DATA / "spider" / "dev.json"]
    qs: list[dict] = []
    for f in files:
        for row in json.load(open(f)):
            qs.append(
                {
                    "query": row["query"],
                    "db_id": row["db_id"],
                    "question": row["question"],
                }
            )
    schemas = json.load(open(DATA / "spider" / "tables.json"))
    return qs, schemas, [str(f) for f in files] + [str(DATA / "spider" / "tables.json")]


def load_sparc() -> tuple[list[dict], list[dict], list[str]]:
    from datasets import load_dataset

    ds = load_dataset("AayushShah/SQL_SparC_Dataset_With_Schema", split="train")
    qs = [
        {"query": r["query"], "db_id": r["database_id"], "question": r["question"]}
        for r in ds
    ]
    schemas = json.load(open(DATA / "spider" / "tables.json"))
    return (
        qs,
        schemas,
        [
            "hf:AayushShah/SQL_SparC_Dataset_With_Schema[train]",
            str(DATA / "spider" / "tables.json"),
        ],
    )


def load_wikisql() -> tuple[list[dict], list[dict] | None, list[str]]:
    from datasets import load_dataset

    qs = []
    for split in ["train", "validation", "test"]:
        ds = load_dataset("kaxap/pg-wikiSQL-sql-instructions-80k", split=split)
        qs += [
            {
                "query": r["sql_query"],
                "db_id": r["wiki_sql_table_id"],
                "question": r["question"],
            }
            for r in ds
        ]
    return qs, None, ["hf:kaxap/pg-wikiSQL-sql-instructions-80k[train+validation+test]"]


def load_bird() -> tuple[list[dict], list[dict], list[str]]:
    from datasets import load_dataset

    ds = load_dataset("micpst/bird", split="dev")
    qs = [
        {"query": r["sql"], "db_id": r["db_id"], "question": r["question"]} for r in ds
    ]
    schemas = json.load(open(DATA / "bird" / "tables.json"))
    return (
        qs,
        schemas,
        ["hf:micpst/bird[dev]", str(DATA / "bird" / "tables.json")],
    )


LOADERS = {
    "spider": load_spider,
    "sparc": load_sparc,
    "wikisql": load_wikisql,
    "bird": load_bird,
}


# ---------------------------------------------------------------------------
# Per-benchmark analysis
# ---------------------------------------------------------------------------
def summarize(dist: dict[str, int], n_total_classes: int = 21) -> dict:
    tot = sum(dist.values())
    share = {c: dist.get(c, 0) / tot for c in CLASSES if dist.get(c, 0)} if tot else {}
    inter = sum(v for k, v in dist.items() if k[:2] in ("2i", "3i", "4i"))
    return {
        "n_cejsq": tot,
        "coverage": round(coverage(dist, n_total_classes), 4),
        "support": len([c for c, v in dist.items() if v > 0]),
        "share_0E": round(dist.get("0E", 0) / tot, 4) if tot else 0.0,
        "share_intersection": round(inter / tot, 4) if tot else 0.0,
        "distribution": {c: dist[c] for c in CLASSES if dist.get(c)},
        "share": {c: round(v, 6) for c, v in share.items()},
    }


def analyze(name: str) -> dict:
    queries, schemas, sources = LOADERS[name]()
    analyzer = (
        SchemaAwareQueryAnalyzer(schemas) if schemas else SpiderQueryAnalyzer()
    )
    classifications, report = analyzer.analyze_all(queries)

    dist_asis: dict[str, int] = {}
    dist_nozero: dict[str, int] = {}
    dist_fixed: dict[str, int] = {}
    n_zero_pred = 0
    n_between = 0
    n_joinpred = 0
    n_tier_changed = 0
    unresolved = 0
    pred_hist_asis: dict[int, int] = {}
    pred_hist_fixed: dict[int, int] = {}

    for c in classifications:
        if not c.is_cejsq:
            continue
        pat = c.pattern_code.rstrip("EMH")
        if "?" in pat or pat == "Xm" or pat not in PATTERNS:
            unresolved += 1
            continue
        cls_asis = f"{pat}{tier(c.n_where_conditions)}"
        dist_asis[cls_asis] = dist_asis.get(cls_asis, 0) + 1
        pred_hist_asis[c.n_where_conditions] = (
            pred_hist_asis.get(c.n_where_conditions, 0) + 1
        )

        if c.n_where_conditions == 0:
            n_zero_pred += 1
        else:
            dist_nozero[cls_asis] = dist_nozero.get(cls_asis, 0) + 1

        npred, had_between, had_join = corrected_predicates(c.query)
        if had_between:
            n_between += 1
        if had_join:
            n_joinpred += 1
        pred_hist_fixed[npred] = pred_hist_fixed.get(npred, 0) + 1
        if npred > 0:
            cls_fixed = f"{pat}{tier(npred)}"
            dist_fixed[cls_fixed] = dist_fixed.get(cls_fixed, 0) + 1
            if cls_fixed != cls_asis:
                n_tier_changed += 1

    out = {
        "sources": sources,
        "n_queries_total": report.total_queries,
        "n_cejsq_classifier": report.cejsq_count,
        "n_unresolved_pattern": unresolved,
        "exclusions": {
            "aggregate": report.excluded_aggregate,
            "group_by": report.excluded_group_by,
            "set_op": report.excluded_set_op,
            "subquery": report.excluded_subquery,
            "or_condition": report.excluded_or_condition,
            "cross_join": report.excluded_cross_join,
        },
        "variants": {
            "as_is": summarize(dist_asis),
            "no_zero_pred": summarize(dist_nozero),
            "fixed_pred": summarize(dist_fixed),
        },
        "issue_i_zero_predicate": {
            "n_zero_predicate_cejsq": n_zero_pred,
            "frac_of_cejsq": round(n_zero_pred / max(sum(dist_asis.values()), 1), 4),
        },
        "issue_ii_predicate_counting": {
            "n_with_between": n_between,
            "n_with_join_predicate_in_where": n_joinpred,
            "n_class_changed_by_fix": n_tier_changed,
            "frac_class_changed": round(
                n_tier_changed / max(sum(dist_asis.values()), 1), 4
            ),
        },
        "predicate_count_hist_as_is": dict(sorted(pred_hist_asis.items())),
        "predicate_count_hist_fixed": dict(sorted(pred_hist_fixed.items())),
    }
    # WikiSQL: coverage under its own feasible class set (only the 3 '0' classes)
    if name == "wikisql":
        out["coverage_own_feasible_3classes"] = round(coverage(dist_asis, 3), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results" / "benchmark_coverage.json"))
    ap.add_argument("--benchmarks", default="spider,sparc,wikisql,bird")
    args = ap.parse_args()

    result = {
        "taxonomy": {"classes": CLASSES, "n_classes": 21},
        "notes": __doc__.strip(),
        "benchmarks": {},
    }
    for name in args.benchmarks.split(","):
        print(f"[build_fig1_data] analyzing {name} ...", file=sys.stderr)
        result["benchmarks"][name] = analyze(name)
        v = result["benchmarks"][name]["variants"]
        print(
            f"  as_is cov={v['as_is']['coverage']} sup={v['as_is']['support']} | "
            f"no_zero cov={v['no_zero_pred']['coverage']} sup={v['no_zero_pred']['support']} | "
            f"fixed cov={v['fixed_pred']['coverage']} sup={v['fixed_pred']['support']}",
            file=sys.stderr,
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
