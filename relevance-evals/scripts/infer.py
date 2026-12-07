"""Step 5 - score with the exported ONNX model (CPU, no torch needed).

    python scripts/infer.py --model export/rel-ettin32 --query "..." --response "..."
    python scripts/infer.py --model export/rel-ettin32 --jsonl pairs.jsonl > scored.jsonl
    python scripts/infer.py --model export/rel-ettin32 --bench
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from releval.infer import RelevanceScorer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=0, help="serve-time window (lower = faster)")
    ap.add_argument("--query", default="")
    ap.add_argument("--response", default="")
    ap.add_argument("--jsonl", help="file with {query, response} per line")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    rs = RelevanceScorer(a.model, quantized=not a.fp32, threads=a.threads, max_len=a.max_len)
    if a.jsonl:
        rows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8") if l.strip()]
        for r, s in zip(rows, rs.score_batch([(r["query"], r["response"]) for r in rows])):
            print(json.dumps({**r, **s}, ensure_ascii=False))
    if a.response:
        print(json.dumps(rs.score(a.query, a.response), indent=2))
    if a.bench:
        q = "What colours can the primary logo use?"
        unit = "The primary logo may appear in Midnight Navy or in white on dark backgrounds. "
        for n_words in (40, 300, 1500, 6000):
            r = (unit * (n_words // 13 + 1))
            rs.score(q, r)
            ts = []
            for _ in range(5 if n_words > 1000 else 20):
                t = time.perf_counter(); rs.score(q, r); ts.append((time.perf_counter() - t) * 1000)
            print(f"~{n_words:>5}-word answer: p50 {np.median(ts):.1f} ms")


if __name__ == "__main__":
    main()
