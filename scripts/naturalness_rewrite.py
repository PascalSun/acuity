"""Does natural-register rewriting raise naturalness while keeping faithfulness?

The register-control set (data/spider/e2_rewrite_scaled) already holds, for the
same uids, the ORIGINAL Acuity natural question and a Sonnet REWRITE that was
literal-gated (every value/condition/strictness preserved, 99.9% pass). Here we
score both with the same blind 1-5 naturalness judge used in the paper and
report the paired means, so we can see how far a faithful rewrite closes the
gap to human questions (4.76 human / 2.70 Acuity in the human study; Sonnet
judge 4.17 / 2.53).
"""
import argparse
import glob
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from talk2metadata.agent import AgentWrapper  # noqa: E402

PROMPT = """You are rating questions written for a database question-answering system.

Rate the following question's NATURALNESS on a 1-5 scale:
5 = perfectly natural, something a real user would type
4 = natural with minor awkwardness
3 = understandable but clearly stilted or overloaded
2 = awkward, hard to parse
1 = barely comprehensible

Judge ONLY fluency/naturalness of the phrasing, not difficulty or length.
Output ONLY a JSON object: {{"rating": <1-5>}}

Question: {question}"""


def rate(agent, q):
    try:
        resp = agent.generate(PROMPT.format(question=q), temperature=0.0)
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", (getattr(resp, "content", resp) or "").strip())
        return int(json.loads(content)["rating"])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--judge", default="anthropic:claude-sonnet-4-5-20250929")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", type=Path,
                    default=Path("docs/papers/FlexBench/results/naturalness_rewrite.json"))
    args = ap.parse_args()

    pairs = []
    for f in sorted(glob.glob("data/spider/e2_rewrite_scaled/*/qa_pairs.json")):
        for p in json.load(open(f))["qa_pairs"]:
            if p.get("question") and p.get("question_original_natural"):
                pairs.append(p)
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    pairs = pairs[: args.n]
    print(f"scoring {len(pairs)} paired (original, rewrite) with {args.judge}")

    provider, model = args.judge.split(":", 1)
    agent = AgentWrapper(provider=provider, model=model)

    jobs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, p in enumerate(pairs):
            jobs.append((i, "orig", ex.submit(rate, agent, p["question_original_natural"])))
            jobs.append((i, "rewr", ex.submit(rate, agent, p["question"])))
        res = {("orig" if k == "orig" else "rewr", i): fut.result() for i, k, fut in jobs}

    orig = [res[("orig", i)] for i in range(len(pairs)) if res[("orig", i)] and res[("rewr", i)]]
    rewr = [res[("rewr", i)] for i in range(len(pairs)) if res[("orig", i)] and res[("rewr", i)]]
    from collections import Counter
    mo, mr = sum(orig) / len(orig), sum(rewr) / len(rewr)
    deltas = [res[("rewr", i)] - res[("orig", i)] for i in range(len(pairs))
              if res[("orig", i)] and res[("rewr", i)]]
    improved = sum(1 for d in deltas if d > 0)

    out = {"judge": args.judge, "n": len(orig),
           "original_mean": round(mo, 3), "rewrite_mean": round(mr, 3),
           "delta_mean": round(mr - mo, 3),
           "pct_improved": round(improved / len(deltas), 3),
           "original_dist": dict(sorted(Counter(orig).items())),
           "rewrite_dist": dict(sorted(Counter(rewr).items())),
           "human_ref_sonnet": 4.17, "acuity_ref_sonnet": 2.53}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.output, "w"), indent=1)
    print(f"original  mean {mo:.2f}   dist {out['original_dist']}")
    print(f"rewrite   mean {mr:.2f}   dist {out['rewrite_dist']}")
    print(f"delta     {mr-mo:+.2f}   ({improved}/{len(deltas)} = {improved/len(deltas):.0%} improved)")
    print(f"human ref (Sonnet) 4.17  ->  rewrite closes {(mr-mo)/(4.17-mo):.0%} of the gap to human")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
