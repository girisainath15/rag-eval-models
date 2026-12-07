"""Step 1 - download and build data/{train,dev,test}.jsonl for hallucination-span detection.

    python scripts/build_data.py --profile quick
    python scripts/build_data.py --extra my_domain.jsonl --extra_weight 3
      (extra rows: {"query"?, "context", "response", "spans": [[start, end], ...]}; [] = clean)

Test = RAGTruth's official test split (+ held-out HaluEval / perturbation rows), so the RAGTruth
numbers are comparable with published span-detection results.
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from halleval import data as hd  # noqa: E402

PROFILES = {"quick": dict(he_qa=3000, he_sum=1000, he_dial=1500),
            "full": dict(he_qa=10000, he_sum=4000, he_dial=5000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--profile", choices=PROFILES, default="quick")
    ap.add_argument("--max_chars", type=int, default=7000,
                    help="drop rows whose context+response exceed this (~1.7k tokens, fits --max_len 2048)")
    ap.add_argument("--perturb_rate", type=float, default=0.4, help="share of clean responses given an edited twin")
    ap.add_argument("--no_halueval", action="store_true", help="RAGTruth + perturbations only")
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--extra_weight", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    P, rng = PROFILES[args.profile], random.Random(args.seed)
    recs = []

    def add(name, rows):
        rows = list(rows)
        print(f"  {name:<24} {len(rows):>7}")
        recs.extend(rows)

    responses, sources = hd.load_ragtruth(os.path.join(args.out, "_cache", "ragtruth"))
    add("ragtruth", hd.convert_ragtruth(responses, sources, args.max_chars))
    if not args.no_halueval:
        for cfg, key in (("qa", "he_qa"), ("summarization", "he_sum"), ("dialogue", "he_dial")):
            add(f"halueval/{cfg}", hd.convert_halueval(
                cfg, hd.hf_rows("pminervini/HaluEval", cfg, "data", P[key], args.seed), args.max_chars))
    for path in args.extra:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        for r in rows:
            r.setdefault("query", "")
            r.setdefault("source", "domain")
            r["label"] = int(bool(r.get("spans")))
            r["weight"] = args.extra_weight
        add(f"extra:{os.path.basename(path)}", rows)

    hd.assign_splits(recs, seed=args.seed)
    add("perturbations", hd.add_perturbations(recs, args.perturb_rate, rng))  # inherit their source's split

    os.makedirs(args.out, exist_ok=True)
    by = collections.defaultdict(list)
    for r in recs:
        by[r["split"]].append(r)
    for sp, rows in by.items():
        rng.shuffle(rows)
        with open(os.path.join(args.out, f"{sp}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    table, warnings = hd.split_report(recs)
    print("\n== split report (halluc = response has a hallucination; length = context+response chars)")
    print(table)
    for w in warnings:
        print("  WARNING", w)
    with open(os.path.join(args.out, "split_report.txt"), "w") as f:
        f.write(table + "\n" + "\n".join(warnings) + "\n")
    unknown = sum(r["spans"] is None for r in recs)
    print(f"rows with exact spans: {len(recs) - unknown} | hallucinated, location unknown "
          f"(need --teacher to be used): {unknown}")


if __name__ == "__main__":
    main()
