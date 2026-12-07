"""Step 1 - download and build data/{train,dev,test}.jsonl.

    python scripts/build_data.py --profile quick      # ~65k train rows
    python scripts/build_data.py --profile full       # ~250k train rows
    python scripts/build_data.py --extra my_domain.jsonl --extra_weight 3
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from releval import data as rd  # noqa: E402

PROFILES = {"quick": dict(nq=12000, marco=12000, squad=6000),
            "full": dict(nq=60000, marco=50000, squad=30000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--profile", choices=PROFILES, default="quick")
    ap.add_argument("--evasive_rate", type=float, default=0.08)
    ap.add_argument("--extra", action="append", default=[], help="JSONL rows {query, response, label}")
    ap.add_argument("--extra_weight", type=float, default=3.0)
    ap.add_argument("--dev", type=float, default=0.05, help="dev fraction (per stratum)")
    ap.add_argument("--test", type=float, default=0.05, help="test fraction (per stratum)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    P, rng = PROFILES[args.profile], random.Random(args.seed)
    recs = []

    def add(name, rows):
        rows = list(rows)
        print(f"  {name:<22} {len(rows):>7}")
        recs.extend(rows)

    nq = rd.hf_rows("sentence-transformers/natural-questions", "pair", "train", P["nq"], args.seed)
    add("natural-questions", rd.pairs_with_negatives(rd.nq_items(nq), "nq", rng, "nq"))
    mm = rd.hf_rows("microsoft/ms_marco", "v1.1", "train", P["marco"], args.seed)
    add("msmarco", rd.pairs_with_negatives(rd.marco_items(mm), "msmarco", rng, "mm"))
    for sp in ("train", "validation", "test"):
        add(f"wikiqa/{sp}", rd.convert_wikiqa(rd.hf_rows("microsoft/wiki_qa", None, sp), sp, rng=rng))
    add("squad/train", rd.convert_squad(rd.hf_rows("rajpurkar/squad_v2", None, "train", P["squad"], args.seed), "train", rng))
    add("squad/validation", rd.convert_squad(rd.hf_rows("rajpurkar/squad_v2", None, "validation", 1500, args.seed), "validation", rng))
    add("concat-same-query", rd.concat_same_query(recs, rng))
    add("evasive", rd.evasive_negatives(recs, args.evasive_rate, rng))

    for path in args.extra:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        for r in rows:
            r.setdefault("split", rd.split_of(f"x-{r['query']}", 0.1, 0.1))
            r.setdefault("source", "domain")
            r["weight"] = args.extra_weight
        add(f"extra:{os.path.basename(path)}", rows)

    # one split for everything: grouped by question, stratified by dataset x label mix x length
    rd.stratified_group_split(recs, dev=args.dev, test=args.test, seed=args.seed)
    os.makedirs(args.out, exist_ok=True)
    by = collections.defaultdict(list)
    for r in recs:
        by[r["split"]].append(r)
    for sp, rows in by.items():
        rng.shuffle(rows)
        with open(os.path.join(args.out, f"{sp}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    table, warnings = rd.split_report(recs)
    print("\n== split report (length: short <300 chars, medium <1500, long >=1500)")
    print(table)
    for w in warnings:
        print("  WARNING", w)
    with open(os.path.join(args.out, "split_report.txt"), "w") as f:
        f.write(table + "\n" + "\n".join(warnings) + "\n")
    lens = sorted(len(r["response"]) for r in recs)
    print(f"response chars: median {lens[len(lens) // 2]}, p95 {lens[int(len(lens) * .95)]}, max {lens[-1]}")


if __name__ == "__main__":
    main()
