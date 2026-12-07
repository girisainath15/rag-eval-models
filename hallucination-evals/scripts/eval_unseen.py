"""Evaluate the exported ONNX model on data it never saw in training.

  halubench  PatronusAI/HaluBench, response level (no spans there): is the answer hallucinated?
             Score = max token probability. HaluEval and RAGTruth parts are dropped (in training);
             kept: FinanceBench, PubMedQA, CovidQA, DROP.
  --jsonl    your own rows {"query"?, "context", "response", "spans": [[start, end], ...]}  ([] = clean)
             -> span-level and token-level scores as well

    python scripts/eval_unseen.py --model export/hall-ettin32
    python scripts/eval_unseen.py --model export/hall-ettin32 --sets none --jsonl my_golden.jsonl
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

from halleval.light import char_prf  # noqa: E402
from halleval.metrics import best_threshold, seq_metrics  # noqa: E402

SEEN = {"halueval", "ragtruth"}


def _norm(s):
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def load_halubench(n, seed):
    from datasets import load_dataset
    ds = load_dataset("PatronusAI/HaluBench", split="test")
    print(f"  HaluBench label values: {sorted({str(v) for v in ds['label']})} (FAIL = hallucinated)")
    by = {}
    for r in ds:
        src = str(r.get("source_ds") or "?")
        lab = str(r["label"]).strip().upper()
        if any(s in _norm(src) for s in SEEN) or lab not in ("PASS", "FAIL"):
            continue
        by.setdefault((src, lab), []).append({"query": r.get("question") or "", "context": r["passage"],
                                              "response": str(r["answer"]), "label": int(lab == "FAIL"),
                                              "spans": None, "set": "halubench", "sub": src})
    rng, out = random.Random(seed), []
    for k in sorted(by):
        rng.shuffle(by[k])
        out += by[k][: n // 2]
    return out


def load_golden(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            spans = r.get("spans")
            rows.append({"query": r.get("query", ""), "context": r["context"], "response": r["response"],
                         "spans": spans, "label": int(bool(spans)) if spans is not None else int(r.get("label", 0)),
                         "set": os.path.basename(path), "sub": r.get("source", "golden")})
    return rows


def summarize(rows, thr):
    y = np.array([r["label"] for r in rows])
    s = np.array([r["score"] for r in rows])
    out = {"n": len(rows)}
    if len(set(y.tolist())) == 2:
        m = seq_metrics(1 - y, 1 - s, 1 - thr)  # flip: high score = hallucinated
        out["response"] = {k: m[k] for k in ("auc", "f1", "precision", "recall", "accuracy")}
        out["hallucinated_caught"] = float((s[y == 1] >= thr).mean())
        out["clean_accepted"] = float((s[y == 0] < thr).mean())
        t = 1 - best_threshold(1 - y, 1 - s)
        out["oracle_threshold"] = t
    with_spans = [r for r in rows if r["spans"] is not None]
    if with_spans:
        out["char_span"] = char_prf([r["pred_spans"] for r in with_spans], [r["spans"] for r in with_spans])
    out["by_source"] = {}
    for sub in sorted({r["sub"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["sub"] == sub]
        yy, ss = y[idx], s[idx]
        if len(idx) >= 20 and len(set(yy.tolist())) == 2:
            mm = seq_metrics(1 - yy, 1 - ss, 1 - thr)
            out["by_source"][sub] = {"n": len(idx), "auc": mm["auc"], "accuracy": mm["accuracy"]}
    return out


def print_summary(name, r):
    print(f"\n== {name}  (n={r['n']})")
    if "response" in r:
        a = r["response"]
        print(f"  response level: AUC {a['auc']:.3f}  F1 {a['f1']:.3f}  precision {a['precision']:.3f}  "
              f"recall {a['recall']:.3f}")
        print(f"  hallucinated caught {r['hallucinated_caught']:.1%} | clean accepted {r['clean_accepted']:.1%} | "
              f"best threshold for this set {r['oracle_threshold']:.3f} (reference only)")
    if "char_span" in r:
        c = r["char_span"]
        print(f"  span level (character overlap): P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}")
    for k, v in r["by_source"].items():
        print(f"  {k[:24]:<24} n={v['n']:<5} AUC {v['auc']:.3f}  accuracy {v['accuracy']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", nargs="+", default=["halubench"], help="halubench, or 'none'")
    ap.add_argument("--jsonl", action="append", default=[])
    ap.add_argument("--n", type=int, default=400, help="rows per source dataset (balanced by label)")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from halleval.infer import HallucinationScorer
    hs = HallucinationScorer(args.model, quantized=not args.fp32)
    thr = args.threshold if args.threshold is not None else hs.thr
    out_dir = args.out or args.model
    print(f"model {args.model} ({'fp32' if args.fp32 else 'int8'}) | token threshold {thr:.3f} | window {hs.max_len}")

    rows = []
    if "halubench" in args.sets:
        print("loading halubench ...")
        rows += load_halubench(args.n, args.seed)
    for path in args.jsonl:
        rows += load_golden(path)
    if not rows:
        sys.exit("nothing to evaluate: pass --sets and/or --jsonl")

    t0 = time.time()
    for r in rows:
        d = hs.detect(r["context"], r["response"], r["query"], thr)
        r["score"], r["pred_spans"], r["windows"] = d["hallucination_score"], d["spans"], d["windows"]
    el = time.time() - t0
    print(f"scored {len(rows)} rows in {el:.1f}s ({1000 * el / len(rows):.1f} ms/row)")

    report = {"model": args.model, "threshold": thr, "sets": {}}
    for name in sorted({r["set"] for r in rows}):
        sub = [r for r in rows if r["set"] == name]
        report["sets"][name] = summarize(sub, thr)
        print_summary(name, report["sets"][name])
    with open(os.path.join(out_dir, "unseen_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, "unseen_predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_dir}/unseen_report.json and unseen_predictions.jsonl")


if __name__ == "__main__":
    main()
