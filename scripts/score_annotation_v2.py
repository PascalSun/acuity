"""Score the v2 faithfulness export against gold (with injected negatives).

Reports Cohen's kappa(human, gold), the confusion matrix, sensitivity (recall on
unfaithful negatives = does the human CATCH planted errors), specificity
(confirmation rate on released positives = gate precision), and any missed
negatives / flagged positives to inspect. Optionally computes inter-rater kappa
against a second export.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

ANN = Path(__file__).resolve().parents[1] / "annotation"
KEY = json.load(open(ANN / "annotation_key_v2.json"))
ITEMS = {it["uid"]: it for it in json.load(open(ANN / "annotation_sample_v2.json"))["faithfulness"]}


def cohen_kappa(pairs):
    cats = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    n = len(pairs)
    obs = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    exp = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    return (obs - exp) / (1 - exp) if exp < 1 else 1.0, obs


def wilson(k, n):
    if n == 0:
        return (0, 0)
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("--rater2", type=Path, default=None)
    args = ap.parse_args()
    faith = json.load(open(args.export))["faith"]

    # collapse "unsure" -> treat as NOT confirming faithful (conservative)
    def human_label(v):
        return "faithful" if v == "faithful" else "unfaithful"

    common = [u for u in faith if u in KEY]
    pairs = [(human_label(faith[u]), KEY[u]["gold"]) for u in common]
    k, obs = cohen_kappa(pairs)

    pos = [u for u in common if KEY[u]["gold"] == "faithful"]
    neg = [u for u in common if KEY[u]["gold"] == "unfaithful"]
    tp = sum(1 for u in neg if human_label(faith[u]) == "unfaithful")   # caught planted error
    tn = sum(1 for u in pos if human_label(faith[u]) == "faithful")     # confirmed released
    sens = tp / len(neg) if neg else 0
    spec = tn / len(pos) if pos else 0
    raw_unsure = sum(1 for u in common if faith[u] == "unsure")

    print("=" * 66)
    print(f"FAITHFULNESS v2 — human vs gold (n={len(common)}: {len(pos)} faithful / {len(neg)} planted-unfaithful)")
    print("=" * 66)
    print(f"Cohen's kappa(human, gold) = {k:.3f}   (raw agreement {obs:.1%})")
    print(f"  sensitivity  (caught planted errors)     = {tp}/{len(neg)} = {sens:.0%}  CI{tuple(round(x,2) for x in wilson(tp,len(neg)))}")
    print(f"  specificity  (confirmed released = gate) = {tn}/{len(pos)} = {spec:.0%}  CI{tuple(round(x,2) for x in wilson(tn,len(pos)))}")
    print(f"  ('unsure' responses, counted as not-confirmed: {raw_unsure})")

    print("\nconfusion (rows human / cols gold):")
    cm = Counter((human_label(faith[u]), KEY[u]["gold"]) for u in common)
    print(f"  {'':12s}{'gold=faith':>12s}{'gold=unfaith':>14s}")
    for h in ("faithful", "unfaithful"):
        print(f"  human={h:8s}{cm[(h,'faithful')]:>10d}{cm[(h,'unfaithful')]:>14d}")

    missed = [u for u in neg if human_label(faith[u]) == "faithful"]
    flagged = [u for u in pos if human_label(faith[u]) != "faithful"]
    if missed:
        print("\nMISSED planted negatives (human said faithful — check the negative is truly bad):")
        for u in missed:
            it = ITEMS[u]
            print(f"  [{it['source']}] {it['question'][:70]}")
            print(f"      SQL: {it['sql'][:90].replace(chr(10),' ')}")
    if flagged:
        print("\nFLAGGED released positives (candidate gate false-positives):")
        for u in flagged:
            it = ITEMS[u]
            print(f"  [{it['source']}/{faith[u]}] {it['question'][:75]}")

    if args.rater2:
        f2 = json.load(open(args.rater2))["faith"]
        common2 = [u for u in faith if u in f2 and u in KEY]
        kk, oo = cohen_kappa([(human_label(faith[u]), human_label(f2[u])) for u in common2])
        print(f"\nINTER-RATER (n={len(common2)}): raw agreement {oo:.1%}, Cohen's kappa {kk:.3f}")


if __name__ == "__main__":
    main()
