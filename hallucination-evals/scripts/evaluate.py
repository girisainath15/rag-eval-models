"""Step 3 - test-set evaluation with the dev-tuned token threshold.

    python scripts/evaluate.py --ckpt runs/hall-ettin32/best
Reports token-level and character-span F1 (RAGTruth's span metric) plus response-level detection
(score = max token probability), overall, per dataset and per length. Writes <ckpt>/test_report.json
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer  # noqa: E402

from halleval.common import encode_rows, evaluate_feats, load_model, pick_device, predict, read_jsonl  # noqa: E402


def line(name, rep):
    t, c, r = rep["token"], rep["char_span"], rep.get("response")
    s = (f"{name:<22} token P/R/F1 {t.get('precision', 0):.3f}/{t.get('recall', 0):.3f}/{t.get('f1', 0):.3f}"
         f" | span F1 {c['f1']:.3f}")
    if r:
        s += f" | response AUC {r['auc']:.3f} F1 {r['f1']:.3f}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=0, help="default: the training length")
    ap.add_argument("--threshold", type=float, default=None, help="override the dev-tuned token threshold")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.ckpt, "hall_meta.json")))
    thr = args.threshold if args.threshold is not None else meta["threshold"]
    max_len = args.max_len or meta["train_max_len"]
    device = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.ckpt, use_fast=True)
    model = load_model(args.ckpt).to(device)
    rows = read_jsonl(os.path.join(args.data, f"{args.split}.jsonl"), args.max_test)
    feats = [f for f in encode_rows(tok, rows, max_len) if f["gold"] is not None or f["label"] == 1]
    probs = predict(model, feats, tok.pad_token_id)
    print(f"device {device} | max_len {max_len} | token threshold {thr:.3f} (from dev) | {len(feats)} rows\n")

    rep = {"threshold": thr, "max_len": max_len, "all": evaluate_feats(feats, probs, thr), "by_source": {},
           "by_length": {}}
    print(line("ALL", rep["all"]))
    print("\n-- by source")
    for src in sorted({f["source"] for f in feats}):
        idx = [i for i, f in enumerate(feats) if f["source"] == src]
        rep["by_source"][src] = evaluate_feats([feats[i] for i in idx], [probs[i] for i in idx], thr)
        print(line(src, rep["by_source"][src]))
    print("\n-- by length (tokens)")
    for name, lo, hi in (("<=512", 0, 512), ("513-1024", 513, 1024), ("1025-2048", 1025, 2048), (">2048", 2049, 10 ** 9)):
        idx = [i for i, f in enumerate(feats) if lo <= len(f["input_ids"]) <= hi]
        if len(idx) >= 20:
            rep["by_length"][name] = evaluate_feats([feats[i] for i in idx], [probs[i] for i in idx], thr)
            print(line(name, rep["by_length"][name]))
    out = os.path.join(args.ckpt, f"{args.split}_report.json")
    json.dump(rep, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
