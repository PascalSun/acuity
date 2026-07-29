"""Score a human-annotation export against the blinded sample.

Task A (faithfulness): every sampled pair is a RELEASED pair (production
gpt-4.1-mini judge = FAITHFUL). Human labels validate the gate: we report the
human-confirmation rate overall and per source, and list any pair the human did
not confirm (candidate gate false-positives to inspect). With a single human
rater vs the judge's constant label, Cohen's kappa is degenerate; it becomes
meaningful only with a second human rater (inter-rater kappa, computed here if
a second export is passed).

Task B (naturalness): questions are 50 Acuity vs 50 original human questions,
source-blinded. We report the human mean-by-source and the gap, alongside the
Sonnet judge's 4.17 (human) / 2.53 (Acuity) for comparison, plus a
Mann-Whitney U test on the two score distributions.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = json.load(open(HERE.parent / "annotation" / "annotation_sample.json"))
SONNET = {"human": 4.17, "acuity": 2.53}  # judge means reported in the paper


def mannwhitney_u(a, b):
    """Two-sided Mann-Whitney U with normal approx + tie correction."""
    n1, n2 = len(a), len(b)
    combined = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        r = (i + j) / 2 + 1  # average rank (1-based)
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    r1 = sum(ranks[k] for k in range(len(combined)) if combined[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    u = min(u1, n1 * n2 - u1)
    mu = n1 * n2 / 2
    # tie-corrected sigma
    tie = 0
    vals = [v for v, _ in combined]
    for v in set(vals):
        t = vals.count(v)
        tie += t ** 3 - t
    N = n1 + n2
    sigma = ((n1 * n2 / 12) * ((N + 1) - tie / (N * (N - 1)))) ** 0.5
    z = (u - mu) / sigma if sigma else 0.0
    # two-sided normal p
    import math
    p = math.erfc(abs(z) / 2 ** 0.5)
    return u1, z, p


def cohen_kappa(labels_a, labels_b, keys):
    cats = sorted(set([labels_a[k] for k in keys] + [labels_b[k] for k in keys]))
    idx = {c: i for i, c in enumerate(cats)}
    n = len(keys)
    obs = sum(1 for k in keys if labels_a[k] == labels_b[k]) / n
    ca = Counter(labels_a[k] for k in keys)
    cb = Counter(labels_b[k] for k in keys)
    exp = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    return (obs - exp) / (1 - exp) if exp < 1 else 1.0, obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("--rater2", type=Path, default=None,
                    help="second human export -> inter-rater kappa")
    args = ap.parse_args()

    exp = json.load(open(args.export))
    faith = exp["faith"]
    nat = {int(k): v for k, v in exp["nat"].items()}

    # ---- Task A: faithfulness ----
    fa = SAMPLE["faithfulness"]
    by_uid = {p["uid"]: p for p in fa}
    print("=" * 64)
    print(f"TASK A  Faithfulness  (annotator: {exp.get('annotator')})")
    print("=" * 64)
    labeled = [u for u in faith if u in by_uid]
    dist = Counter(faith[u] for u in labeled)
    print(f"labeled {len(labeled)}/{len(fa)}   {dict(dist)}")

    # human "confirms faithful" vs judge (all released = faithful)
    per_src = defaultdict(lambda: [0, 0, 0])  # confirm, not-confirm(unfaithful), unsure
    not_confirmed = []
    for u in labeled:
        src = by_uid[u]["source"]
        lab = faith[u]
        if lab == "faithful":
            per_src[src][0] += 1
        elif lab == "unfaithful":
            per_src[src][1] += 1
            not_confirmed.append((u, src, "unfaithful"))
        else:
            per_src[src][2] += 1
            not_confirmed.append((u, src, "unsure"))
    conf = dist.get("faithful", 0)
    n = len(labeled)
    # Wilson 95% lower bound on the confirmation rate
    import math
    phat = conf / n
    z = 1.96
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    print(f"\nhuman-confirmed FAITHFUL: {conf}/{n} = {phat:.1%}  "
          f"(Wilson 95% CI [{centre-half:.1%}, {centre+half:.1%}])")
    print("by source (confirm / unfaithful / unsure):")
    for s in sorted(per_src):
        c, uf, un = per_src[s]
        tot = c + uf + un
        print(f"  {s:8s}  {c}/{tot} = {c/tot:.0%}   (unfaithful {uf}, unsure {un})")
    if not_confirmed:
        print("\nnot-confirmed pairs (inspect as candidate gate false-positives):")
        for u, s, lab in not_confirmed:
            q = by_uid[u]["question"]
            print(f"  [{s}/{lab}] {u[:8]}  {q[:80]}")

    # ---- Task B: naturalness ----
    nrows = SAMPLE["naturalness"]
    print("\n" + "=" * 64)
    print("TASK B  Naturalness  (1=mechanical .. 5=fully natural, blinded)")
    print("=" * 64)
    scores = defaultdict(list)
    for row in nrows:
        nid = row["nid"]
        if nid in nat:
            scores[row["origin"]].append(nat[nid])
    for origin in ("human", "acuity"):
        s = scores[origin]
        mean = sum(s) / len(s)
        d = Counter(s)
        print(f"  {origin:6s}  n={len(s):3d}  human-mean={mean:.2f}   "
              f"Sonnet-judge={SONNET[origin]:.2f}   dist={dict(sorted(d.items()))}")
    if scores["human"] and scores["acuity"]:
        gap_h = sum(scores["human"]) / len(scores["human"])
        gap_a = sum(scores["acuity"]) / len(scores["acuity"])
        u1, zz, p = mannwhitney_u(scores["human"], scores["acuity"])
        print(f"\n  human - Acuity gap: {gap_h - gap_a:+.2f}   "
              f"(Sonnet judge gap {SONNET['human']-SONNET['acuity']:+.2f})")
        print(f"  Mann-Whitney U={u1:.0f}, z={zz:.2f}, p={p:.2e}  "
              f"({'significant' if p < 0.05 else 'n.s.'} at .05)")

    # ---- optional inter-rater kappa ----
    if args.rater2:
        exp2 = json.load(open(args.rater2))
        f2 = exp2["faith"]
        common = [u for u in faith if u in f2 and u in by_uid]
        k, obs = cohen_kappa(faith, f2, common)
        print("\n" + "=" * 64)
        print(f"INTER-RATER (n={len(common)}): raw agreement {obs:.1%}, Cohen's kappa {k:.3f}")


if __name__ == "__main__":
    main()
