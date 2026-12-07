"""Step 5 - score with the exported ONNX model (CPU, no torch needed).

    python scripts/infer.py --model export/ctx-ettin32 --query "..." --context "..."
    python scripts/infer.py --model export/ctx-ettin32 --query "..." --chunks chunks.json   # ["chunk 1", ...]
    python scripts/infer.py --model export/ctx-ettin32 --jsonl pairs.jsonl > scored.jsonl   # {query, context}
    python scripts/infer.py --model export/ctx-ettin32 --bench
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from ctxeval.infer import ContextScorer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=0, help="serve-time window (lower = faster)")
    ap.add_argument("--query", default="")
    ap.add_argument("--context", default="", help="one chunk, or the whole joined context")
    ap.add_argument("--chunks", help="JSON file with a list of chunk strings")
    ap.add_argument("--jsonl", help="file with {query, context} per line")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    cs = ContextScorer(a.model, quantized=not a.fp32, threads=a.threads, max_len=a.max_len)

    if a.jsonl:
        rows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8") if l.strip()]
        for r, s in zip(rows, cs.score_batch([(r["query"], r["context"]) for r in rows])):
            print(json.dumps({**r, **s}, ensure_ascii=False))
    if a.context:
        print(json.dumps(cs.score(a.query, a.context), indent=2))
    if a.chunks:
        chunks = json.load(open(a.chunks, encoding="utf-8"))
        print(json.dumps(cs.score_chunks(a.query, chunks), indent=2))
    if a.bench:
        q = "What colours can the primary logo use?"
        unit = "The primary logo may appear in Midnight Navy or in white on dark backgrounds. "
        for n_words in (100, 400, 1500, 6000):
            c = unit * (n_words // 13 + 1)
            cs.score(q, c)
            ts = []
            for _ in range(5 if n_words > 1000 else 20):
                t = time.perf_counter(); cs.score(q, c); ts.append((time.perf_counter() - t) * 1000)
            print(f"~{n_words:>5}-word context: p50 {np.median(ts):.1f} ms")
        chunks = [unit * 15] * 5
        ts = []
        for _ in range(10):
            t = time.perf_counter(); cs.score_chunks(q, chunks); ts.append((time.perf_counter() - t) * 1000)
        print(f"5 chunks x ~200 words (score_chunks): p50 {np.median(ts):.1f} ms")


if __name__ == "__main__":
    main()
