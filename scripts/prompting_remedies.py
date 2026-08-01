"""Do prompting remedies close the interpretation gap? (Result 3 follow-up)

Two remedies are measured on the intersection classes (2i/3i/4i) of the full
Spider Acuity set, the region where models fail most:

  in-context examples : one or three same-class exemplars drawn from OTHER
                        databases, records in records/spider_fewshot/
  canonical restatement : the same queries asked in the template form,
                        records in records/spider_canonical/

Both are compared against the natural-form baseline in
records/spider_natural/acuity_final/ on exactly the questions each arm answered.

Writes results/prompting_remedies_spider.json.

Usage:  python scripts/prompting_remedies.py
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "prompting_remedies_spider.json"
NATURAL = ROOT / "records" / "spider_natural" / "acuity_final"
FEWSHOT = ROOT / "records" / "spider_fewshot"
CANONICAL = ROOT / "records" / "spider_canonical"


def verdicts(directory: Path, keep: set[str] | None = None) -> dict[str, float]:
    """uid -> 1.0/0.0 over records with status ok."""
    out: dict[str, float] = {}
    if not directory.is_dir():
        return out
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text())
        for r in payload.get("records", payload if isinstance(payload, list) else []):
            if str(r.get("status")) != "ok":
                continue
            if keep is not None and r["uid"] not in keep:
                continue
            out[r["uid"]] = 1.0 if str(r["correct"]) == "True" else 0.0
    return out


def paired(arm: dict[str, float], base: dict[str, float]) -> dict:
    common = sorted(set(arm) & set(base))
    return {
        "n": len(common),
        "arm": round(mean(arm[u] for u in common), 4),
        "baseline": round(mean(base[u] for u in common), 4),
        "delta_points": round(100 * (mean(arm[u] for u in common) - mean(base[u] for u in common)), 2),
    }


def main() -> None:
    result: dict[str, dict] = {"in_context_examples": {}, "canonical_restatement": {}}

    for arm_dir in sorted(p for p in FEWSHOT.iterdir() if p.is_dir()):
        arm = arm_dir.name                                   # intersections_1shot / _3shot
        result["in_context_examples"][arm] = {}
        for model_dir in sorted(p for p in arm_dir.iterdir() if p.is_dir()):
            model = model_dir.name
            shot = verdicts(model_dir)
            base = verdicts(NATURAL / model, keep=set(shot))
            result["in_context_examples"][arm][model] = paired(shot, base)

    # canonical restatement, restricted to the same intersection questions
    intersection_uids: set[str] = set()
    for model_dir in (FEWSHOT / "intersections_3shot").iterdir():
        intersection_uids |= set(verdicts(model_dir))
    for model_dir in sorted(p for p in CANONICAL.iterdir() if p.is_dir()):
        for sub in ([model_dir] if any(model_dir.glob("*.json")) else sorted(model_dir.iterdir())):
            pass
    for model_dir in sorted((CANONICAL / "acuity_canonical").iterdir()) if (CANONICAL / "acuity_canonical").is_dir() \
            else sorted(p for p in CANONICAL.iterdir() if p.is_dir()):
        model = model_dir.name
        canon = verdicts(model_dir, keep=intersection_uids)
        if not canon:
            continue
        base = verdicts(NATURAL / model, keep=set(canon))
        result["canonical_restatement"][model] = paired(canon, base)

    result["intersection_questions"] = len(intersection_uids)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
