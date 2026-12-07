"""Step 1 - download and build data/{train,dev,test,test_long}.jsonl for context relevance.

    python scripts/build_data.py --profile quick
    python scripts/build_data.py --profile quick --long_train     # also train on long chunk sets
    python scripts/build_data.py --extra my_domain.jsonl --extra_weight 3

test_long.jsonl holds multi-chunk contexts of ~20k characters (~5k tokens) built only from
TEST questions; evaluate them with: python scripts/evaluate.py --split test_long
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ctxeval import data as cd  # noqa: E402

PROFILES = {"quick": dict(marco=15000, squad=15000, nq=12000),
            "full": dict(marco=60000, squad=60000, nq=50000)}


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--profile", choices=PROFILES, default="quick")
    ap.add_argument("--composite_rate", type=float, default=0.15, help="share of positives turned into chunk sets")
    ap.add_argument("--medium_chars", type=int, default=3500, help="chunk-set size that fits --max_len 1024")
    ap.add_argument("--long_chars", type=int, default=20000, help="long chunk-set size (~5k tokens)")
    ap.add_argument("--long_train", action="store_true",
                    help="also put long chunk sets in train/dev (then train with --max_len 4096 or more)")
    ap.add_argument("--extra", action="append", default=[], help="JSONL rows {query, context, label}")
    ap.add_argument("--extra_weight", type=float, default=3.0)
    ap.add_argument("--dev", type=float, default=0.05)
    ap.add_argument("--test", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    P, rng = PROFILES[args.profile], random.Random(args.seed)
    recs = []

    def add(name, rows):
        rows = list(rows)
        print(f"  {name:<24} {len(rows):>7}")
        recs.extend(rows)

    add("msmarco", cd.convert_msmarco(cd.hf_rows("microsoft/ms_marco", "v1.1", "train", P["marco"], args.seed), rng))
    add("squad_v2", cd.convert_squad(cd.hf_rows("rajpurkar/squad_v2", None, "train", P["squad"], args.seed), rng))
    add("natural-questions", cd.convert_nq(
        cd.hf_rows("sentence-transformers/natural-questions", "pair", "train", P["nq"], args.seed), rng))
    pool = [r["context"] for r in recs]
    add("composite-medium", cd.make_composites(recs, rng, args.medium_chars, args.composite_rate, "medium", pool))

    for path in args.extra:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        for r in rows:
            r.setdefault("source", "domain")
            r["weight"] = args.extra_weight
        add(f"extra:{os.path.basename(path)}", rows)

    # one split for everything: grouped by question, stratified by dataset x label mix x length
    cd.stratified_group_split(recs, dev=args.dev, test=args.test, seed=args.seed)

    # long chunk sets: always for test questions (test_long.jsonl), optionally for train/dev
    # (all labels passed in: positives become chunk sets, the query's own negatives become fillers)
    test_rows = [r for r in recs if r["split"] == "test" and not r["source"].startswith("composite")]
    long_test = cd.make_composites(test_rows, rng, args.long_chars, 1.0, "long", pool)
    if args.long_train:
        trdv = [r for r in recs if r["split"] != "test" and not r["source"].startswith("composite")]
        add("composite-long (train/dev)", cd.make_composites(trdv, rng, args.long_chars, args.composite_rate,
                                                             "long", pool))

    os.makedirs(args.out, exist_ok=True)
    by = collections.defaultdict(list)
    for r in recs:
        by[r["split"]].append(r)
    for sp, rows in by.items():
        rng.shuffle(rows)
        write(os.path.join(args.out, f"{sp}.jsonl"), rows)
    write(os.path.join(args.out, "test_long.jsonl"), long_test)

    table, warnings = cd.split_report(recs)
    print("\n== split report (length: short <600 chars, medium <4000, long >=4000)")
    print(table)
    for w in warnings:
        print("  WARNING", w)
    with open(os.path.join(args.out, "split_report.txt"), "w") as f:
        f.write(table + "\n" + "\n".join(warnings) + "\n")
    lens = sorted(len(r["context"]) for r in recs)
    print(f"context chars: median {lens[len(lens) // 2]}, p95 {lens[int(len(lens) * .95)]}, max {lens[-1]}")
    print(f"test_long.jsonl: {len(long_test)} rows, median "
          f"{sorted(len(r['context']) for r in long_test)[len(long_test) // 2] if long_test else 0} chars")


if __name__ == "__main__":
    main()
