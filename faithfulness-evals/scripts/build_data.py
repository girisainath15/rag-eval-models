"""Step 1 - download and build data/{train,dev,test}.jsonl for faithfulness.

    python scripts/build_data.py --profile quick
    python scripts/build_data.py --extra my_domain.jsonl --extra_weight 3
      (extra rows: {"query": optional, "context": ..., "response": ..., "label": 1 faithful | 0 not})
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from faitheval import data as fd  # noqa: E402

PROFILES = {"quick": dict(he_qa=4000, he_sum=1500, he_dial=2000, anli=9000),
            "full": dict(he_qa=10000, he_sum=5000, he_dial=6000, anli=30000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--profile", choices=PROFILES, default="quick")
    ap.add_argument("--max_chars", type=int, default=7000,
                    help="drop rows whose context+response exceed this (~1.7k tokens, fits --max_len 2048)")
    ap.add_argument("--sentence_rate", type=float, default=0.3, help="share of RAGTruth sentences kept as rows")
    ap.add_argument("--perturb_rate", type=float, default=0.3)
    ap.add_argument("--extra", action="append", default=[])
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

    responses, sources = fd.load_ragtruth(os.path.join(args.out, "_cache", "ragtruth"))
    add("ragtruth (+sentences)", fd.convert_ragtruth(responses, sources, args.max_chars, args.sentence_rate, rng))
    for cfg, key in (("qa", "he_qa"), ("summarization", "he_sum"), ("dialogue", "he_dial")):
        add(f"halueval/{cfg}", fd.convert_halueval(
            cfg, fd.hf_rows("pminervini/HaluEval", cfg, "data", P[key], args.seed), args.max_chars))
    per_round = P["anli"] // 3
    for rnd in ("r1", "r2", "r3"):
        add(f"anli/{rnd}", fd.convert_anli(fd.hf_rows("facebook/anli", None, f"train_{rnd}", per_round, args.seed)))
    add("perturbations", fd.add_perturbations([r for r in recs if r["source"] != "ragtruth/sentence"],
                                               args.perturb_rate, rng))
    for path in args.extra:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        for r in rows:
            r.setdefault("query", "")
            r.setdefault("source", "domain")
            r["weight"] = args.extra_weight
        add(f"extra:{os.path.basename(path)}", rows)

    # one split for everything: grouped by context, stratified by dataset x label mix x length
    fd.stratified_group_split(recs, dev=args.dev, test=args.test, seed=args.seed)
    os.makedirs(args.out, exist_ok=True)
    by = collections.defaultdict(list)
    for r in recs:
        by[r["split"]].append(r)
    for sp, rows in by.items():
        rng.shuffle(rows)
        with open(os.path.join(args.out, f"{sp}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    table, warnings = fd.split_report(recs)
    print("\n== split report (length = context+response: short <800 chars, medium <3000, long)")
    print(table)
    for w in warnings:
        print("  WARNING", w)
    with open(os.path.join(args.out, "split_report.txt"), "w") as f:
        f.write(table + "\n" + "\n".join(warnings) + "\n")
    lens = sorted(len(r["context"]) + len(r["response"]) for r in recs)
    print(f"context+response chars: median {lens[len(lens) // 2]}, p95 {lens[int(len(lens) * .95)]}, max {lens[-1]}")


if __name__ == "__main__":
    main()
