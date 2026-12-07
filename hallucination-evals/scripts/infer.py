"""Step 5 - detect hallucinated spans with the exported ONNX model (CPU, no torch needed).

    python scripts/infer.py --model export/hall-ettin32 \
        --context "Acme was founded in 1998 in Austin by Jane Ortiz." \
        --response "Acme was founded in 2004 by Jane Ortiz in Seattle."
    python scripts/infer.py --model export/hall-ettin32 --context_file doc.txt --response "..."
    python scripts/infer.py --model export/hall-ettin32 --jsonl rows.jsonl > scored.jsonl   # {query?, context, response}
    python scripts/infer.py --model export/hall-ettin32 --bench
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from halleval.infer import HallucinationScorer  # noqa: E402


def highlight(text, spans):
    out, last = [], 0
    for s in spans:
        out.append(text[last:s["start"]])
        out.append(f"[[{text[s['start']:s['end']]}]]")
        last = s["end"]
    return "".join(out) + text[last:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=0, help="serve-time window (lower = faster)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--query", default="")
    ap.add_argument("--context", default="")
    ap.add_argument("--context_file")
    ap.add_argument("--response", default="")
    ap.add_argument("--jsonl")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    hs = HallucinationScorer(a.model, quantized=not a.fp32, threads=a.threads, max_len=a.max_len)
    ctx = open(a.context_file, encoding="utf-8").read() if a.context_file else a.context

    if a.jsonl:
        for line in open(a.jsonl, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                print(json.dumps({**r, **hs.detect(r["context"], r["response"], r.get("query", ""), a.threshold)},
                                 ensure_ascii=False))
    if a.response:
        out = hs.detect(ctx, a.response, a.query, a.threshold)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        print("\n" + highlight(a.response, out["spans"]) + "   ([[ ]] = flagged as unsupported)")
    if a.bench:
        unit = "The primary logo may appear in Midnight Navy or in white on dark backgrounds. "
        resp = "The logo can appear in Midnight Navy. It may also be red on light backgrounds."
        for n_words in (100, 500, 1500, 6000):
            c = unit * (n_words // 13 + 1)
            hs.detect(c, resp)
            ts = []
            for _ in range(5 if n_words > 1000 else 20):
                t = time.perf_counter(); r = hs.detect(c, resp); ts.append((time.perf_counter() - t) * 1000)
            print(f"~{n_words:>5}-word context ({r['windows']} window(s)): p50 {np.median(ts):.1f} ms")


if __name__ == "__main__":
    main()
