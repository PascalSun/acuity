"""Build a discrimination-capable faithfulness annotation set (v2).

Reuses the 100 released positives from annotation_sample.json (gold = faithful,
production judge = faithful) and injects controlled UNFAITHFUL negatives built
by attaching a same-source / same-target-table SIBLING's SQL to a real released
question (the question then invents/drops conditions vs the shown SQL -> gold =
unfaithful; no prose is edited). Positives + negatives are shuffled and blinded;
gold labels live in a SEPARATE key file, never in the page. Cohen's
kappa(human, gold) then measures whether the annotator is discriminating, and
the negatives complete the 2x2 for judge-vs-human agreement.

Task B (naturalness) is omitted from v2 (already airtight, n=50/50, p=1e-13) —
score it from the previous export.
"""
import json
import os
import hashlib
import random
from collections import defaultdict
from pathlib import Path

SEED = 43
N_NEG = {"spider": 10, "bird": 7, "wamex": 4, "acywa": 4}  # ~ proportional to positives
ANN = Path(__file__).resolve().parents[1] / "annotation"
KAIA = Path(os.environ.get("T2M_ROOT", "/Users/pascal/DrSun/KAIA/Talk2Metadata"))

POOL_GLOBS = {
    "spider": "data/spider/qa/flexbench/*/qa_pairs.json",
    "bird": "data/bird/qa/flexbench/*/qa_pairs.json",
    "wamex": "data/wamex/e2_set/wamex/qa_pairs.json",
    "acywa": "data/acywa/e2_set/acywa/qa_pairs.json",
}


def fake_uid(seed_str):
    h = hashlib.sha1(seed_str.encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def load_pool(source):
    import glob
    pairs = []
    for f in sorted(glob.glob(str(KAIA / POOL_GLOBS[source]))):
        db = Path(f).parent.name if source in ("spider", "bird") else source
        d = json.load(open(f))
        ps = d.get("qa_pairs", d) if isinstance(d, dict) else d
        for p in ps:
            p["_db"] = db
            pairs.append(p)
    return pairs


def build_negatives(source, k, taken_uids, rng):
    pool = load_pool(source)
    by_dbtab = defaultdict(list)
    for p in pool:
        tab = (p.get("metadata") or {}).get("target_table")
        by_dbtab[(p["_db"], tab)].append(p)
    bases = [p for p in pool
             if p["uid"] not in taken_uids
             and len(by_dbtab[(p["_db"], (p.get("metadata") or {}).get("target_table"))]) >= 2]
    rng.shuffle(bases)
    out = []
    for base in bases:
        if len(out) >= k:
            break
        tab = (base.get("metadata") or {}).get("target_table")
        sibs = [q for q in by_dbtab[(base["_db"], tab)]
                if q["uid"] != base["uid"]
                and (q.get("involved_filters") or []) != (base.get("involved_filters") or [])
                and q.get("sql") != base.get("sql")]
        if not sibs:
            continue
        sib = rng.choice(sibs)
        uid = fake_uid(base["uid"] + "|" + sib["uid"])
        out.append({
            "item": {"uid": uid, "db": base["_db"], "source": source,
                     "question": base["question"], "sql": sib["sql"],
                     "strategy": base.get("strategy"), "tier": base.get("tier")},
            "gold": {"gold": "unfaithful", "source": source,
                     "question_uid": base["uid"], "sql_uid": sib["uid"],
                     "strategy": base.get("strategy")},
        })
    if len(out) < k:
        raise SystemExit(f"only {len(out)}/{k} negatives for {source}")
    return out


def main():
    rng = random.Random(SEED)
    sample = json.load(open(ANN / "annotation_sample.json"))
    positives = sample["faithfulness"]  # 100 released, gold = faithful
    taken = {p["uid"] for p in positives}

    key = {p["uid"]: {"gold": "faithful", "judge": "faithful",
                      "source": p["source"], "strategy": p.get("strategy")}
           for p in positives}

    items = list(positives)
    for source, k in N_NEG.items():
        negs = build_negatives(source, k, taken, rng)
        for n in negs:
            items.append(n["item"])
            key[n["item"]["uid"]] = n["gold"]
            taken.add(n["item"]["uid"])

    rng.shuffle(items)

    out = {"faithfulness": items, "naturalness": [], "seed": SEED}
    json.dump(out, open(ANN / "annotation_sample_v2.json", "w"), indent=1)
    json.dump(key, open(ANN / "annotation_key_v2.json", "w"), indent=1)

    npos = sum(1 for v in key.values() if v["gold"] == "faithful")
    nneg = sum(1 for v in key.values() if v["gold"] == "unfaithful")
    print(f"v2 faithfulness set: {len(items)} items = {npos} faithful + {nneg} unfaithful")
    print(f"  negatives by source: {N_NEG}")
    print(f"  -> {ANN/'annotation_sample_v2.json'}  +  annotation_key_v2.json")

    # regenerate the page from the v1 template, swapping DATA + localStorage key
    html = (ANN / "annotate.html").read_text()
    start = html.find("const DATA = ")
    end = html.find("\n", start)
    new_data = "const DATA = " + json.dumps(out, ensure_ascii=False) + ";"
    html = html[:start] + new_data + html[end:]
    html = html.replace('"acuity_ann"', '"acuity_ann_v2"')  # fresh localStorage -> full blind redo
    html = html.replace("acuity_human_annotations", "acuity_human_annotations_v2")  # download name
    (ANN / "annotate_v2.html").write_text(html)
    print(f"  -> {ANN/'annotate_v2.html'}  (localStorage key acuity_ann_v2, Task B skipped)")


if __name__ == "__main__":
    main()
