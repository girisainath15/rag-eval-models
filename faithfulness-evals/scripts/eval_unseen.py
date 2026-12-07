"""Evaluate the exported ONNX model on faithfulness benchmarks it never saw in training.

  halubench  PatronusAI/HaluBench: RAG answers labelled PASS/FAIL. Its HaluEval and RAGTruth parts
             are dropped (both are in training); kept: FinanceBench, PubMedQA, CovidQA, DROP.
  aggrefact  lytang/LLM-AggreFact (test): claims vs. documents from 10+ fact-checking sets.
             GATED: run `huggingface-cli login` and accept its terms on the dataset page first.
             Its RAGTruth part is dropped (in training). Evaluation only, per its licence terms.
  --jsonl    your own rows {"query"?, "context", "response", "label": 1 faithful | 0 not}

    python scripts/eval_unseen.py --model export/faith-ettin32
    python scripts/eval_unseen.py --model export/faith-ettin32 --sets halubench aggrefact --n 400
    python scripts/eval_unseen.py --model export/faith-ettin32 --sets none --jsonl my_golden.jsonl

Writes <out>/unseen_report.json + unseen_predictions.jsonl.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from faitheval.metrics import best_threshold, seq_metrics  # noqa: E402

SEEN = {"halueval", "ragtruth"}  # sources used in training: excluded from "unseen" sets
LEN_BUCKETS = [(0, 512, "<=512"), (513, 2048, "513-2048"), (2049, 8192, "2049-8192"), (8193, 10 ** 9, ">8192")]


def _norm(s):
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def per_source_sample(rows, n, seed):
    """Up to n rows per source, balanced by label where possible."""
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault((r["sub"], r["label"]), []).append(r)
    out = []
    for key in sorted(by):
        rs = by[key]
        rng.shuffle(rs)
        out += rs[: n // 2]
    return out


def load_halubench(n, seed):
    from datasets import load_dataset
    ds = load_dataset("PatronusAI/HaluBench", split="test")
    vals = sorted({str(v) for v in ds["label"]})
    print(f"  HaluBench label values: {vals} (PASS = faithful -> 1, FAIL = hallucinated -> 0)")
    rows = []
    for r in ds:
        src = str(r.get("source_ds") or "?")
        if any(s in _norm(src) for s in SEEN):
            continue
        lab = str(r["label"]).strip().upper()
        if lab not in ("PASS", "FAIL"):
            continue
        rows.append({"query": r.get("question") or "", "context": r["passage"], "response": str(r["answer"]),
                     "label": int(lab == "PASS"), "set": "halubench", "sub": src})
    return per_source_sample(rows, n, seed)


def load_aggrefact(n, seed):
    from datasets import load_dataset
    ds = load_dataset("lytang/LLM-AggreFact", split="test")
    rows = []
    for r in ds:
        if any(s in _norm(r["dataset"]) for s in SEEN):
            continue
        rows.append({"query": "", "context": r["doc"], "response": r["claim"], "label": int(r["label"]),
                     "set": "aggrefact", "sub": r["dataset"]})
    return per_source_sample(rows, n, seed)


def load_golden(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows.append({"query": r.get("query", ""), "context": r["context"], "response": r["response"],
                         "label": int(r["label"]), "set": os.path.basename(path), "sub": r.get("source", "golden")})
    return rows


def summarize(rows, thr):
    y = np.array([r["label"] for r in rows])
    s = np.array([r["score"] for r in rows])
    out = {"n": len(rows), "at_deployed_threshold": seq_metrics(y, s, thr)}
    pos, neg = y == 1, y == 0
    out["faithful_accepted"] = float((s[pos] >= thr).mean()) if pos.any() else float("nan")
    out["unfaithful_caught"] = float((s[neg] < thr).mean()) if neg.any() else float("nan")
    out["balanced_accuracy"] = float(np.nanmean([out["faithful_accepted"], out["unfaithful_caught"]]))
    if len(set(y.tolist())) == 2:
        t = best_threshold(y, s)
        out["oracle_threshold"] = {"threshold": t, **{k: v for k, v in seq_metrics(y, s, t).items()
                                                      if k in ("f1", "precision", "recall", "accuracy")}}
    out["by_source"], out["by_length"] = {}, {}
    for sub in sorted({r["sub"] for r in rows}):
        m = np.array([r["sub"] == sub for r in rows])
        if m.sum() >= 20:
            sm = seq_metrics(y[m], s[m], thr)
            out["by_source"][sub] = {"n": int(m.sum()), "auc": sm["auc"], "accuracy": sm["accuracy"],
                                     "f1_unfaithful": sm["f1"]}
    toks = np.array([r["tokens"] for r in rows])
    for lo, hi, name in LEN_BUCKETS:
        m = (toks >= lo) & (toks <= hi)
        if m.sum() >= 20:
            sm = seq_metrics(y[m], s[m], thr)
            out["by_length"][name] = {"n": int(m.sum()), "auc": sm["auc"], "accuracy": sm["accuracy"]}
    return out


def print_summary(name, r):
    a = r["at_deployed_threshold"]
    print(f"\n== {name}  (n={r['n']})")
    print(f"  AUC {a['auc']:.3f} | balanced accuracy {r['balanced_accuracy']:.3f} | "
          f"F1 (unfaithful) {a['f1']:.3f}  precision {a['precision']:.3f}  recall {a['recall']:.3f}")
    print(f"  faithful accepted {r['faithful_accepted']:.1%} | unfaithful caught {r['unfaithful_caught']:.1%}")
    if "oracle_threshold" in r:
        o = r["oracle_threshold"]
        print(f"  best threshold for THIS set would be {o['threshold']:.3f} -> F1 {o['f1']:.3f} (reference only)")
    for k, v in r["by_source"].items():
        print(f"  {k[:24]:<24} n={v['n']:<5} AUC {v['auc']:.3f}  accuracy {v['accuracy']:.3f}")
    for k, v in r["by_length"].items():
        print(f"  length {k:<10} n={v['n']:<5} AUC {v['auc']:.3f}  accuracy {v['accuracy']:.3f}")


def print_errors(rows, thr, k=4):
    cut = lambda t: (t[:110].replace("\n", " ") + "...") if len(t) > 110 else t.replace("\n", " ")  # noqa: E731
    fr = sorted([r for r in rows if r["label"] == 1 and r["score"] < thr], key=lambda r: r["score"])[:k]
    fa = sorted([r for r in rows if r["label"] == 0 and r["score"] >= thr], key=lambda r: -r["score"])[:k]
    if fr:
        print("  worst false alarms (faithful, scored low):")
        for r in fr:
            print(f"    {r['score']:.3f} [{r['sub']}] R: {cut(r['response'])}")
    if fa:
        print("  worst misses (unfaithful, scored high):")
        for r in fa:
            print(f"    {r['score']:.3f} [{r['sub']}] R: {cut(r['response'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", nargs="+", default=["halubench"], help="halubench aggrefact, or 'none'")
    ap.add_argument("--jsonl", action="append", default=[])
    ap.add_argument("--n", type=int, default=400, help="rows per source dataset (balanced by label)")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from faitheval.common_light import premise
    from faitheval.infer import FaithfulnessScorer
    fs = FaithfulnessScorer(args.model, quantized=not args.fp32)
    thr = args.threshold if args.threshold is not None else fs.thr
    out_dir = args.out or args.model
    print(f"model {args.model} ({'fp32' if args.fp32 else 'int8'}) | threshold {thr:.3f} | window {fs.max_len}")

    rows = []
    loaders = {"halubench": load_halubench, "aggrefact": load_aggrefact}
    for s in [x for x in args.sets if x != "none"]:
        print(f"loading {s} ...")
        rows += loaders[s](args.n, args.seed)
    for path in args.jsonl:
        rows += load_golden(path)
    if not rows:
        sys.exit("nothing to evaluate: pass --sets and/or --jsonl")
    print(f"{len(rows)} rows to score")

    t0 = time.time()
    res = fs.score_batch([(r["context"], r["response"], r["query"]) for r in rows])
    el = time.time() - t0
    for r, sc in zip(rows, res):
        r["score"], r["mode"] = sc["faithfulness"], sc["mode"]
        r["tokens"] = len(fs.tok(premise(r["query"], r["context"]), r["response"], truncation=False)["input_ids"])
    print(f"scored in {el:.1f}s ({1000 * el / len(rows):.1f} ms/row); "
          f"{sum(r['mode'] == 'sentences' for r in rows)} rows needed long-context sentence mode")

    report = {"model": args.model, "threshold": thr, "sets": {}}
    for name in sorted({r["set"] for r in rows}):
        sub = [r for r in rows if r["set"] == name]
        report["sets"][name] = summarize(sub, thr)
        print_summary(name, report["sets"][name])
        print_errors(sub, thr)
    report["overall"] = summarize(rows, thr)
    print_summary("OVERALL", report["overall"])
    with open(os.path.join(out_dir, "unseen_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, "unseen_predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_dir}/unseen_report.json and unseen_predictions.jsonl")


if __name__ == "__main__":
    main()
