"""Step 4 - export the faithfulness model to ONNX (fp32 + int8), verify against PyTorch at several lengths, benchmark.
Runs on CPU on purpose: the exported model is for CPU serving.

    python scripts/export.py --ckpt runs/faith-ettin32/best --out export/faith-ettin32
"""
import argparse
import inspect
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from faitheval.common import load_model, max_positions, model_input_names  # noqa: E402


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def make_input(tok, n_tokens):
    from faitheval.common import premise
    ctx = "Brand guide: the primary logo uses Midnight Navy or white on dark backgrounds. " * 2000
    return tok(premise("Which colours can the logo use?", ctx), "The logo can be Midnight Navy or white.",
               truncation="only_first", max_length=n_tokens, return_tensors="pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--serve_max_len", type=int, default=0, help="default: the model's full window")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    meta = json.load(open(os.path.join(args.ckpt, "faith_meta.json")))
    tok = AutoTokenizer.from_pretrained(args.ckpt, use_fast=True)
    model = load_model(args.ckpt, attn="eager").eval()   # eager attention exports most reliably
    assert model_input_names(model)[:2] == ["input_ids", "attention_mask"]
    window = max_positions(model)

    path = os.path.join(args.out, "model.onnx")
    ex = make_input(tok, 64)
    kw = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"],
              dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "logits": {0: "b"}},
              opset_version=args.opset, do_constant_folding=True)
    has_dynamo = "dynamo" in inspect.signature(torch.onnx.export).parameters
    try:
        torch.onnx.export(Wrap(model), (ex["input_ids"], ex["attention_mask"]), path, **kw,
                          **({"dynamo": False} if has_dynamo else {}))
    except Exception as e:
        if not has_dynamo:
            raise
        print(f"TorchScript export failed ({e}); trying dynamo exporter")
        torch.onnx.export(Wrap(model), (ex["input_ids"], ex["attention_mask"]), path, **kw, dynamo=True)

    from onnxruntime.quantization import QuantType, quantize_dynamic
    qpath = os.path.join(args.out, "model.int8.onnx")
    quantize_dynamic(path, qpath, weight_type=QuantType.QInt8, per_channel=True)
    tok.save_pretrained(args.out)
    json.dump({"window": window, "serve_max_len": args.serve_max_len or window,
               "threshold": meta["threshold"], "base": meta["base"]},
              open(os.path.join(args.out, "faith_config.json"), "w"), indent=2)
    print(f"fp32 {os.path.getsize(path) / 1e6:.0f} MB | int8 {os.path.getsize(qpath) / 1e6:.0f} MB | window {window}")

    # verify at several lengths: catches shapes accidentally frozen during tracing
    for name, p in (("fp32", path), ("int8", qpath)):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        for n in sorted({x for x in (32, 256, 1024, 4096, window) if x <= window}):
            enc = make_input(tok, n)
            with torch.no_grad():
                ref = torch.sigmoid(model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits).item()
            feed = {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()}
            got = float(1 / (1 + np.exp(-sess.run(None, feed)[0].item())))
            sess.run(None, feed)
            ts = []
            for _ in range(3 if n > 2048 else 10):
                t = time.perf_counter(); sess.run(None, feed); ts.append((time.perf_counter() - t) * 1000)
            flag = "" if abs(got - ref) < 0.03 else "   <-- MISMATCH: serve fp32 (--fp32) or retry export"
            print(f"[{name}] {enc['input_ids'].shape[1]:>5} tokens  |diff| {abs(got - ref):.4f}  p50 {np.median(ts):.1f} ms{flag}")
    print(f"ready: {args.out}")


if __name__ == "__main__":
    main()
