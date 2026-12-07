"""Fast hallucination-span detection with ONNX Runtime (no torch needed).

    from halleval.infer import HallucinationScorer
    hs = HallucinationScorer("export/hall-ettin32")
    hs.detect(context, response, query="optional question")
    # {"hallucination_score": 0.93, "is_hallucinated": True,
    #  "spans": [{"start": 20, "end": 24, "text": "2004", "score": 0.93}], "windows": 1}

Long contexts are split into overlapping windows and run as one batch. A response token counts as
hallucinated only if NO window supports it (its probability = min over windows), so a claim
backed anywhere in the document is not flagged.
"""
import json
import os

import numpy as np

from .light import merge_spans, premise


class HallucinationScorer:
    def __init__(self, model_dir, quantized=True, threads=0, max_len=0, max_windows=16, max_batch_tokens=16384):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.cfg = json.load(open(os.path.join(model_dir, "hall_config.json")))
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

    def _windows(self, query, context, response):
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

    def _encode(self, a, b):
        try:
            return self.tok(a, b, truncation="only_first", max_length=self.max_len, return_offsets_mapping=True)
        except Exception:
            return self.tok(a, b, truncation="longest_first", max_length=self.max_len, return_offsets_mapping=True)

    def _token_probs(self, encs):
        """Probabilities of the response tokens for each encoding (batched, length-sorted)."""
        order = sorted(range(len(encs)), key=lambda j: len(encs[j]["input_ids"]))
        out = [None] * len(encs)
        k = 0
        while k < len(order):
            L = len(encs[order[min(k + 32, len(order)) - 1]]["input_ids"])
            cap = self.max_batch_tokens if L <= 1024 else max(L, self.max_batch_tokens * 1024 // L)
            bs = max(1, min(32, cap // max(1, L)))
            idx = order[k:k + bs]
            T = max(len(encs[j]["input_ids"]) for j in idx)
            ids = np.full((len(idx), T), self.tok.pad_token_id, dtype=np.int64)
            mask = np.zeros((len(idx), T), dtype=np.int64)
            for r, j in enumerate(idx):
                n = len(encs[j]["input_ids"])
                ids[r, :n], mask[r, :n] = encs[j]["input_ids"], 1
            logits = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            logits = logits.reshape(logits.shape[0], logits.shape[1])
            probs = 1 / (1 + np.exp(-logits))
            for r, j in enumerate(idx):
                sids, offs = encs[j].sequence_ids(), encs[j]["offset_mapping"]
                keep = [i for i, s in enumerate(sids) if s == 1 and offs[i][1] > offs[i][0]]
                out[j] = (probs[r, keep], [tuple(offs[i]) for i in keep])
            k += bs
        return out

    def detect(self, context, response, query="", threshold=None):
        thr = self.thr if threshold is None else threshold
        windows = self._windows(query, context, response)
        res = self._token_probs([self._encode(premise(query, w), response) for w in windows])
        probs, offs = res[0]
        for p, o in res[1:]:
            if len(p) == len(probs):
                probs = np.minimum(probs, p)  # supported if ANY window supports it
        spans = merge_spans(response, offs, probs, thr)
        score = float(probs.max()) if len(probs) else 0.0
        return {"hallucination_score": round(score, 4), "is_hallucinated": score >= thr,
                "spans": spans, "windows": len(windows)}

    def detect_batch(self, items, threshold=None):
        """items: list of (context, response, query)."""
        return [self.detect(c, r, q, threshold) for c, r, q in items]
