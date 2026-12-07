"""Fast faithfulness scoring with ONNX Runtime (no torch needed).

    from faitheval.infer import FaithfulnessScorer
    fs = FaithfulnessScorer("export/faith-ettin32")
    fs.score(context, response, query="optional question")        # one score
    fs.explain(context, response, query="...")                     # + per-sentence breakdown

How long inputs are handled:
  - question + context + response fit the window -> one pass over the whole response.
  - context longer than the window -> it is split into overlapping windows, the response is split
    into sentences, and each sentence is scored against every window. A sentence is supported if
    ANY window supports it; the response is only as faithful as its least-supported sentence
    (score = min over sentences of max over windows). This handles answers that combine facts
    from different parts of a long document.
"""
import json
import os

import numpy as np

from .common_light import premise, sentences_with_offsets


class FaithfulnessScorer:
    def __init__(self, model_dir, quantized=True, threads=0, max_len=0, max_windows=16, max_batch_tokens=16384):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.cfg = json.load(open(os.path.join(model_dir, "faith_config.json")))
        self.max_len = int(max_len or self.cfg["serve_max_len"])
        self.thr = float(self.cfg["threshold"])
        self.tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        p = os.path.join(model_dir, "model.int8.onnx" if quantized else "model.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        self.max_windows, self.max_batch_tokens = max_windows, max_batch_tokens

    # ------------------------------------------------------------------ core
    def _probs(self, pairs):
        """pairs: list of (segment A = question+context, segment B = claim). Batched, length-sorted."""
        enc = []
        for a, b in pairs:
            try:
                e = self.tok(a, b, truncation="only_first", max_length=self.max_len)
            except Exception:
                e = self.tok(a, b, truncation="longest_first", max_length=self.max_len)
            enc.append(e)
        order = sorted(range(len(pairs)), key=lambda j: len(enc[j]["input_ids"]))
        probs = np.zeros(len(pairs), dtype=np.float32)
        k = 0
        while k < len(order):
            L = len(enc[order[min(k + 64, len(order)) - 1]]["input_ids"])
            bs = max(1, min(64, self.max_batch_tokens // max(1, L)))
            idx = order[k:k + bs]
            T = max(len(enc[j]["input_ids"]) for j in idx)
            ids = np.full((len(idx), T), self.tok.pad_token_id, dtype=np.int64)
            mask = np.zeros((len(idx), T), dtype=np.int64)
            for r, j in enumerate(idx):
                n = len(enc[j]["input_ids"])
                ids[r, :n], mask[r, :n] = enc[j]["input_ids"], 1
            logits = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0].reshape(-1)
            probs[idx] = 1 / (1 + np.exp(-logits))
            k += bs
        return probs

    def _context_windows(self, query, context, response):
        overhead = len(self.tok(premise(query, ""), response)["input_ids"])
        budget = self.max_len - overhead - 4
        enc = self.tok(context, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        if len(offs) <= budget or budget < 64:
            return [context]
        stride, out = int(budget * 0.8), []
        for s in range(0, len(offs), stride):
            e = min(s + budget, len(offs))
            out.append(context[offs[s][0]:offs[e - 1][1]])
            if e == len(offs) or len(out) >= self.max_windows:
                break
        return out

    # ------------------------------------------------------------------ public API
    def score(self, context, response, query="", sentences=False):
        windows = self._context_windows(query, context, response)
        if len(windows) == 1 and not sentences:
            p = float(self._probs([(premise(query, windows[0]), response)])[0])
            return {"faithfulness": round(p, 4), "is_faithful": p >= self.thr, "mode": "whole", "windows": 1}

        sents = [s for s in sentences_with_offsets(response) if len(s[2].strip()) >= 15] or \
            [(0, len(response), response)]
        pairs = [(premise(query, w), s[2].strip()) for s in sents for w in windows]
        probs = self._probs(pairs).reshape(len(sents), len(windows))
        per_sent = probs.max(axis=1)  # supported if ANY window supports it
        overall = float(per_sent.min())  # as faithful as the weakest sentence
        return {
            "faithfulness": round(overall, 4),
            "is_faithful": overall >= self.thr,
            "mode": "sentences",
            "windows": len(windows),
            "sentences": [{"text": s[2].strip(), "start": s[0], "end": s[1], "score": round(float(p), 4),
                           "supported": bool(p >= self.thr)} for s, p in zip(sents, per_sent)],
        }

    def explain(self, context, response, query=""):
        """Same as score() but always returns the per-sentence breakdown (which claim is unsupported)."""
        return self.score(context, response, query, sentences=True)

    def score_batch(self, items):
        """items: list of (context, response, query). Whole-response mode only; long contexts fall
        back to score() one by one."""
        out, simple = [None] * len(items), []
        for i, (c, r, q) in enumerate(items):
            if len(self._context_windows(q, c, r)) == 1:
                simple.append(i)
            else:
                out[i] = self.score(c, r, q)
        if simple:
            probs = self._probs([(premise(items[i][2], items[i][0]), items[i][1]) for i in simple])
            for i, p in zip(simple, probs):
                out[i] = {"faithfulness": round(float(p), 4), "is_faithful": bool(p >= self.thr),
                          "mode": "whole", "windows": 1}
        return out
