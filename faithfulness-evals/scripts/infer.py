"""Step 5 - score with the exported ONNX model (CPU, no torch needed).

    python scripts/infer.py --model export/faith-ettin32 \
        --context "Acme was founded in 1998 by Jane Ortiz." --response "Acme was founded in 2004."
    python scripts/infer.py --model export/faith-ettin32 --context_file doc.txt --response "..." --explain
    python scripts/infer.py --model export/faith-ettin32 --jsonl rows.jsonl > scored.jsonl   # {query?, context, response}
    python scripts/infer.py --model export/faith-ettin32 --bench
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from faitheval.infer import FaithfulnessScorer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=0, help="serve-time window (lower = faster)")
    ap.add_argument("--query", default="", help="optional question")
    ap.add_argument("--context", default="")
    ap.add_argument("--context_file", help="read the context from a text file")
    ap.add_argument("--response", default="")
    ap.add_argument("--explain", action="store_true", help="per-sentence breakdown")
    ap.add_argument("--jsonl")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    fs = FaithfulnessScorer(a.model, quantized=not a.fp32, threads=a.threads, max_len=a.max_len)
    ctx = open(a.context_file, encoding="utf-8").read() if a.context_file else a.context

    if a.jsonl:
        rows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8") if l.strip()]
        res = fs.score_batch([(r["context"], r["response"], r.get("query", "")) for r in rows])
        for r, s in zip(rows, res):
            print(json.dumps({**r, **s}, ensure_ascii=False))
    if a.response:
        out = fs.explain(ctx, a.response, a.query) if a.explain else fs.score(ctx, a.response, a.query)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    if a.bench:
        unit = "The primary logo may appear in Midnight Navy or in white on dark backgrounds. "
        resp = "The logo can appear in Midnight Navy. It may also be white on dark backgrounds."
        for n_words in (100, 500, 1500, 6000):
            c = unit * (n_words // 13 + 1)
            fs.score(c, resp)
            ts = []
            for _ in range(5 if n_words > 1000 else 20):
                t = time.perf_counter(); r = fs.score(c, resp); ts.append((time.perf_counter() - t) * 1000)
            print(f"~{n_words:>5}-word context ({r['mode']}, {r['windows']} window(s)): p50 {np.median(ts):.1f} ms")


if __name__ == "__main__":
    main()
