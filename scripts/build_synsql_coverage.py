"""Structural coverage of a deterministic 15K sample of SynSQL-2.5M (OmniSQL).

The paper claims (i) "a 15K sample of SynSQL-2.5M attains 0.65 under our
coverage formula" and (ii) "98--99% of SynSQL's questions carry only one or two
filters".  Neither had an artifact; this script recomputes both.

Corpus: /Users/pascal/DrSun/KAIA/Talk2Metadata/data/omnisql/data.json
        a 9.4 GB pretty-printed JSON list of 2,544,390 records with fields
        db_id, sql_complexity, question_style, question, external_knowledge,
        cot, sql.  It is streamed line-by-line (never loaded whole): the file is
        indent=2 pretty-printed, so a top-level record starts at a line equal to
        "  {" and ends at "  }" / "  },", and JSON escapes every embedded
        newline, so line boundaries are safe.

Sampling rule (deterministic, no reservoir):
        N = 2,544,390 (asserted while streaming)
        idx = sorted(random.Random(SEED).sample(range(N), 15000)),  SEED = 42
        i.e. a uniform simple random sample without replacement over record
        positions; only the selected records are json-parsed.

Classification: the same CEJSQ gate and filter-tier rule as Task A
(talk2metadata.analysis.spider.query_analyzer.SpiderQueryAnalyzer): aggregates,
GROUP BY/HAVING, set ops, subqueries, CROSS JOIN and OR-in-WHERE are out of
scope; tier E = 1-2 predicates, M = 3-5, H = 6+.

Join-pattern axis -- IMPORTANT DEVIATION.  Task A uses SchemaAwareQueryAnalyzer,
which resolves path-vs-intersection from each database's foreign-key graph
(tables.json).  SynSQL's synthetic schemas are NOT available locally (only
data.json was downloaded), so the FK graph does not exist.  We therefore resolve
the join shape from the query's own join graph, which is what the taxonomy is
defined on anyway: root = the first FROM table, edges = equi-join conditions
(ON ... and column=column conjuncts in WHERE).  A star of k depth-1 branches at
the root is `ki`; a chain of depth d from the root is `dp`.  Anything else
(branching below the root, depth > 3, k > 4, unparseable) is counted as
out-of-taxonomy and excluded from the distribution, and reported separately.
For comparison we also report the schema-free join-COUNT-only classification of
the unmodified SpiderQueryAnalyzer, whose 2/3-join labels are ambiguous
(`2p_or_2i`, `3p_or_3i`).

Usage:
    python scripts/build_synsql_coverage.py \
        [--n 15000] [--seed 42] [--out results/synsql_coverage.json]
"""

from __future__ import annotations

import argparse
import json

import os
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "generator"))
sys.path.insert(0, str(REPO / "scripts"))

from build_fig1_data import (  # noqa: E402
    CLASSES,
    PATTERNS,
    corrected_predicates,
    coverage,
    tier,
)
from talk2metadata.analysis.spider.query_analyzer import (  # noqa: E402
    QueryClassification,
    SpiderQueryAnalyzer,
)

CORPUS = Path(
    os.environ.get(
        "SYNSQL_PATH", "/Users/pascal/DrSun/KAIA/Talk2Metadata/data/omnisql/data.json"
    )
)
N_RECORDS = 2_544_390

# ---------------------------------------------------------------------------
# Join-graph parsing
# ---------------------------------------------------------------------------
# FROM/JOIN <table> [AS] [alias]
_TABLE_REF = re.compile(
    r"\b(?:FROM|JOIN)\s+([`\"\[]?\w+[`\"\]]?)(?:\s+(?:AS\s+)?([`\"\[]?\w+[`\"\]]?))?",
    re.IGNORECASE,
)
_RESERVED = {
    "on",
    "where",
    "inner",
    "left",
    "right",
    "full",
    "outer",
    "join",
    "group",
    "order",
    "limit",
    "union",
    "select",
    "and",
    "or",
}
_ON_COND = re.compile(
    r"\bON\b\s+([`\"\[]?\w+[`\"\]]?)\s*\.\s*[`\"\[]?\w+[`\"\]]?\s*=\s*"
    r"([`\"\[]?\w+[`\"\]]?)\s*\.\s*[`\"\[]?\w+[`\"\]]?",
    re.IGNORECASE,
)
_WHERE_JOIN = re.compile(
    r"([`\"\[]?\w+[`\"\]]?)\s*\.\s*[`\"\[]?\w+[`\"\]]?\s*=\s*"
    r"([`\"\[]?\w+[`\"\]]?)\s*\.\s*[`\"\[]?\w+[`\"\]]?"
)


def _clean(tok: str | None) -> str | None:
    if not tok:
        return None
    return tok.strip("`\"[]").lower()


def join_shape(sql: str, n_joins: int) -> str:
    """Return a taxonomy pattern code from the query's own join graph.

    Returns one of 0/1p/2p/3p/2i/3i/4i, or "" when out of taxonomy / unparseable.
    """
    if n_joins == 0:
        return "0"
    if n_joins == 1:
        return "1p"

    # nodes: alias if present else table name; keep FROM order for the root
    nodes: list[str] = []
    for m in _TABLE_REF.finditer(sql):
        tbl = _clean(m.group(1))
        alias = _clean(m.group(2))
        if alias in _RESERVED:
            alias = None
        node = alias or tbl
        if node and node not in nodes:
            nodes.append(node)
    if len(nodes) != n_joins + 1:
        return ""
    root = nodes[0]
    nodeset = set(nodes)

    edges: set[frozenset] = set()
    for m in _ON_COND.finditer(sql):
        a, b = _clean(m.group(1)), _clean(m.group(2))
        if a in nodeset and b in nodeset and a != b:
            edges.add(frozenset((a, b)))
    for m in _WHERE_JOIN.finditer(sql):
        a, b = _clean(m.group(1)), _clean(m.group(2))
        if a in nodeset and b in nodeset and a != b:
            edges.add(frozenset((a, b)))
    if len(edges) != len(nodes) - 1:
        return ""  # not a tree (cycle, missing/extra join condition)

    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for e in edges:
        a, b = tuple(e)
        adj[a].add(b)
        adj[b].add(a)

    # connectivity / tree check
    seen, stack = {root}, [root]
    depth = {root: 0}
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                depth[v] = depth[u] + 1
                stack.append(v)
    if len(seen) != len(nodes):
        return ""

    k = len(adj[root])
    if k >= 2:
        # star intersection: every non-root node must be a depth-1 leaf
        if max(depth.values()) != 1 or k > 4:
            return ""
        return f"{k}i"
    # path from the root
    if any(len(adj[n]) > 2 for n in nodes):
        return ""
    d = max(depth.values())
    if d > 3 or d != n_joins:
        return ""
    return f"{d}p"


class SynSQLAnalyzer(SpiderQueryAnalyzer):
    """SpiderQueryAnalyzer with the join axis resolved from the query join graph."""

    def _infer_pattern(self, c: QueryClassification) -> str:
        pat = join_shape(c.query, c.n_joins)
        if not pat:
            return f"X{tier(c.n_where_conditions)}"
        return f"{pat}{tier(c.n_where_conditions)}"


# ---------------------------------------------------------------------------
# Streaming sampler
# ---------------------------------------------------------------------------
def stream_sample(path: Path, n: int, seed: int) -> list[dict]:
    wanted = sorted(random.Random(seed).sample(range(N_RECORDS), n))
    want_set = set(wanted)
    out: list[dict] = []
    idx = -1
    buf: list[str] | None = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if s == "  {":
                idx += 1
                buf = ["{"] if idx in want_set else None
                continue
            if s in ("  }", "  },"):
                if buf is not None:
                    buf.append("}")
                    out.append(json.loads("".join(buf)))
                    buf = None
                continue
            if buf is not None:
                buf.append(s)
    total = idx + 1
    if total != N_RECORDS:
        raise RuntimeError(f"expected {N_RECORDS} records, streamed {total}")
    if len(out) != n:
        raise RuntimeError(f"sampled {len(out)} != {n}")
    return out


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(REPO / "results" / "synsql_coverage.json"))
    ap.add_argument(
        "--extra-seeds",
        default="1,7,123,2024",
        help="Additional seeds used only to report sampling sensitivity.",
    )
    args = ap.parse_args()

    print(f"[synsql] streaming {CORPUS} ...", file=sys.stderr)
    sample = stream_sample(CORPUS, args.n, args.seed)
    print(f"[synsql] sampled {len(sample)} records", file=sys.stderr)

    queries = [
        {"query": r["sql"], "db_id": r["db_id"], "question": r["question"]}
        for r in sample
    ]

    # --- primary: join-graph-resolved taxonomy ------------------------------
    analyzer = SynSQLAnalyzer()
    cls, report = analyzer.analyze_all(queries)

    dist_asis: dict[str, int] = {}
    dist_nozero: dict[str, int] = {}
    dist_fixed: dict[str, int] = {}
    out_of_taxonomy = 0
    n_zero_pred = 0
    pred_hist_cejsq: dict[int, int] = {}
    pred_hist_all: dict[int, int] = {}
    pred_hist_fixed_all: dict[int, int] = {}
    complexity_all: dict[str, int] = {}
    complexity_cejsq: dict[str, int] = {}

    for rec, c in zip(sample, cls):
        complexity_all[rec["sql_complexity"]] = (
            complexity_all.get(rec["sql_complexity"], 0) + 1
        )
        # filter counts over the WHOLE sample (the "98-99%" claim is about
        # SynSQL's questions, not only the in-scope ones)
        raw = _raw_pred_count(c.query)
        pred_hist_all[raw] = pred_hist_all.get(raw, 0) + 1
        fx, _, _ = corrected_predicates(c.query)
        pred_hist_fixed_all[fx] = pred_hist_fixed_all.get(fx, 0) + 1

        if not c.is_cejsq:
            continue
        complexity_cejsq[rec["sql_complexity"]] = (
            complexity_cejsq.get(rec["sql_complexity"], 0) + 1
        )
        pat = c.pattern_code.rstrip("EMH")
        if pat not in PATTERNS:
            out_of_taxonomy += 1
            continue
        k = f"{pat}{tier(c.n_where_conditions)}"
        dist_asis[k] = dist_asis.get(k, 0) + 1
        pred_hist_cejsq[c.n_where_conditions] = (
            pred_hist_cejsq.get(c.n_where_conditions, 0) + 1
        )
        if c.n_where_conditions == 0:
            n_zero_pred += 1
        else:
            dist_nozero[k] = dist_nozero.get(k, 0) + 1
        npred, _, _ = corrected_predicates(c.query)
        if npred > 0:
            kf = f"{pat}{tier(npred)}"
            dist_fixed[kf] = dist_fixed.get(kf, 0) + 1

    # --- comparison: unmodified join-count-only classifier ------------------
    base_cls, _ = SpiderQueryAnalyzer().analyze_all(queries)
    dist_base: dict[str, int] = {}
    for c in base_cls:
        if c.is_cejsq:
            dist_base[c.pattern_code] = dist_base.get(c.pattern_code, 0) + 1

    def summ(d: dict[str, int]) -> dict:
        tot = sum(d.values())
        inter = sum(v for k, v in d.items() if k[:2] in ("2i", "3i", "4i"))
        return {
            "n": tot,
            "coverage": round(coverage(d), 4),
            "support": len([1 for v in d.values() if v > 0]),
            "share_0E": round(d.get("0E", 0) / tot, 4) if tot else 0.0,
            "share_intersection": round(inter / tot, 4) if tot else 0.0,
            "distribution": {c: d[c] for c in CLASSES if d.get(c)},
            "share": {
                c: round(d[c] / tot, 6) for c in CLASSES if d.get(c) and tot
            },
        }

    n_cejsq = report.cejsq_count
    result = {
        "corpus": str(CORPUS),
        "n_corpus_records": N_RECORDS,
        "sampling": {
            "rule": "sorted(random.Random(seed).sample(range(2544390), n))",
            "seed": args.seed,
            "n": args.n,
        },
        "notes": __doc__.strip(),
        "in_scope": {
            "n_sample": len(queries),
            "n_cejsq": n_cejsq,
            "frac_cejsq": round(n_cejsq / len(queries), 4),
            "n_cejsq_out_of_taxonomy_join_shape": out_of_taxonomy,
            "frac_in_taxonomy_of_sample": round(
                sum(dist_asis.values()) / len(queries), 4
            ),
            "exclusions": {
                "aggregate": report.excluded_aggregate,
                "group_by": report.excluded_group_by,
                "set_op": report.excluded_set_op,
                "subquery": report.excluded_subquery,
                "or_condition": report.excluded_or_condition,
                "cross_join": report.excluded_cross_join,
            },
        },
        "variants": {
            "as_is": summ(dist_asis),
            "no_zero_pred": summ(dist_nozero),
            "fixed_pred": summ(dist_fixed),
        },
        "join_count_only_classifier": {
            "distribution": dict(sorted(dist_base.items(), key=lambda kv: -kv[1])),
            "coverage": round(coverage(dist_base), 4),
            "support": len(dist_base),
        },
        "zero_predicate": {
            "n": n_zero_pred,
            "frac_of_in_taxonomy_cejsq": round(
                n_zero_pred / max(sum(dist_asis.values()), 1), 4
            ),
        },
        "filter_counts": {
            "whole_sample_and_count": dict(sorted(pred_hist_all.items())),
            "whole_sample_corrected": dict(sorted(pred_hist_fixed_all.items())),
            "cejsq_and_count": dict(sorted(pred_hist_cejsq.items())),
        },
        "sql_complexity": {
            "whole_sample": complexity_all,
            "cejsq": complexity_cejsq,
        },
    }

    # 98-99% claim: share of questions with <= 2 filters
    for key in ["whole_sample_and_count", "whole_sample_corrected", "cejsq_and_count"]:
        h = result["filter_counts"][key]
        tot = sum(h.values())
        le2 = sum(v for k, v in h.items() if int(k) <= 2)
        le2nz = sum(v for k, v in h.items() if 1 <= int(k) <= 2)
        result["filter_counts"][key + "_share_le2"] = round(le2 / tot, 4)
        result["filter_counts"][key + "_share_1or2"] = round(le2nz / tot, 4)

    # --- sampling sensitivity: same pipeline, other seeds --------------------
    sens = {str(args.seed): result["variants"]["as_is"]["coverage"]}
    sens_sup = {str(args.seed): result["variants"]["as_is"]["support"]}
    for sd in [int(s) for s in args.extra_seeds.split(",") if s.strip()]:
        s2 = stream_sample(CORPUS, args.n, sd)
        q2 = [{"query": r["sql"], "db_id": r["db_id"], "question": r["question"]} for r in s2]
        c2, _ = SynSQLAnalyzer().analyze_all(q2)
        d2: dict[str, int] = {}
        for c in c2:
            if not c.is_cejsq:
                continue
            p = c.pattern_code.rstrip("EMH")
            if p not in PATTERNS:
                continue
            kk = f"{p}{tier(c.n_where_conditions)}"
            d2[kk] = d2.get(kk, 0) + 1
        sens[str(sd)] = round(coverage(d2), 4)
        sens_sup[str(sd)] = len(d2)
        print(f"[synsql] seed {sd}: coverage {sens[str(sd)]}", file=sys.stderr)
    result["seed_sensitivity_as_is"] = {"coverage": sens, "support": sens_sup}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "notes"}, indent=2)[:4000])
    print(f"wrote {args.out}")


def _raw_pred_count(sql: str) -> int:
    """The classifier's own predicate count: #AND in the WHERE body + 1."""
    m = re.search(
        r"\bWHERE\b(.+?)(?:\bORDER\b|\bLIMIT\b|\bGROUP\b|$)", sql, re.IGNORECASE | re.S
    )
    if not m:
        return 0
    body = m.group(1).strip()
    if not body:
        return 0
    return len(re.findall(r"\bAND\b", body, re.IGNORECASE)) + 1


if __name__ == "__main__":
    main()
