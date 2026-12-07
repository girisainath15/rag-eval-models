"""Step 3 - test-set evaluation with the dev-tuned threshold (never re-tuned on test).

    python scripts/evaluate.py --ckpt runs/ctx-ettin32/best                      # test.jsonl
    python scripts/evaluate.py --ckpt runs/ctx-ettin32/best --split test_long    # ~5k-token chunk sets
Writes <ckpt>/test_report.json (or test_long_report.json)
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from ctxeval.common import (encode_rows, length_buckets, load_model, model_input_names,  # noqa: E402
                            pick_device, read_jsonl, score_feats)
from ctxeval.metrics import seq_metrics  # noqa: E402


def fmt(m):
    return "  ".join(f"{k}={m[k]:.3f}" if isinstance(m[k], float) else f"{k}={m[k]}"
                     for k in ("n", "violation_rate", "auc", "accuracy", "f1", "precision", "recall") if k in m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--split", default="test", choices=["test", "test_long", "dev"])
    ap.add_argument("--max_len", type=int, default=0,
                    help="default: 2x the training length (test) or the full window (test_long)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.ckpt, "ctx_meta.json")))
    thr = meta["threshold"]
    max_len = args.max_len or (meta["window"] if args.split == "test_long"
                               else min(meta["window"], 2 * meta["train_max_len"]))
    device = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.ckpt, use_fast=True)
    model = load_model(args.ckpt).to(device)
    rows = read_jsonl(os.path.join(args.data, f"{args.split}.jsonl"), args.max_test)
    feats = encode_rows(tok, rows, max_len)
    scores = score_feats(model, feats, tok.pad_token_id, model_input_names(model))
    y = np.array([int(f["label"]) for f in feats])
    src = np.array([f["source"] for f in feats])

    rep = {"device": str(device), "max_len": max_len, "threshold": thr, "all": seq_metrics(y, scores, thr),
           "by_length": {}, "by_source": {}}
    print(f"device {device} | max_len {max_len} | threshold {thr:.3f} (from dev)\n")
    print(f"{'ALL':<22} {fmt(rep['all'])}")
    print("\n-- by length (tokens)")
    for name, m in length_buckets(feats).items():
        if m.sum() > 20 and len(set(y[m].tolist())) == 2:
            rep["by_length"][name] = seq_metrics(y[m], scores[m], thr)
            print(f"{name:<22} {fmt(rep['by_length'][name])}")
    print("\n-- by source")
    for s in sorted(set(src.tolist())):
        m = src == s
        rep["by_source"][s] = seq_metrics(y[m], scores[m], thr)
        print(f"{s:<22} {fmt(rep['by_source'][s])}")
    json.dump(rep, open(os.path.join(args.ckpt, f"{args.split}_report.json"), "w"), indent=2)
    print(f"\nwrote {args.ckpt}/{args.split}_report.json")


if __name__ == "__main__":
    main()
