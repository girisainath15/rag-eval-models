"""Fast relevancy scoring with ONNX Runtime (no torch needed).

    from releval.infer import RelevanceScorer
    rs = RelevanceScorer("export/rel-ettin32")
    rs.score("How do I reset my password?", "Click 'Forgot password' on the sign-in page ...")
    rs.score_batch([(q1, a1), (q2, a2)])

CLI:  python scripts/infer.py --model export/rel-ettin32 --query "..." --response "..."
      python scripts/infer.py --model export/rel-ettin32 --bench
"""
import json
import os

import numpy as np


class RelevanceScorer:
    def __init__(self, model_dir, quantized=True, threads=0, max_len=0, max_batch_tokens=16384):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.cfg = json.load(open(os.path.join(model_dir, "rel_config.json")))
        self.max_len = int(max_len or self.cfg["serve_max_len"])
        self.thr = float(self.cfg["threshold"])
        self.tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        p = os.path.join(model_dir, "model.int8.onnx" if quantized else "model.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        self.max_batch_tokens = max_batch_tokens

    def _windows(self, query, response):
        """Fits in the window -> one pass. Longer -> overlapping answer windows, max score wins."""
        q_len = len(self.tok(query, add_special_tokens=True)["input_ids"])
        budget = self.max_len - q_len - 2
        enc = self.tok(response, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        if len(offs) <= budget or budget < 64:
            return [response]
        stride, out = int(budget * 0.8), []
        for s in range(0, len(offs), stride):
            e = min(s + budget, len(offs))
            out.append(response[offs[s][0]:offs[e - 1][1]])
            if e == len(offs):
                break
        return out

    def score_batch(self, items):
        jobs = []  # (item index, query, response window)
        for i, (q, r) in enumerate(items):
            for w in self._windows(q, r):
                jobs.append((i, q, w))
        enc = [self.tok(q, w, truncation="only_second", max_length=self.max_len) for _, q, w in jobs]
        order = sorted(range(len(jobs)), key=lambda j: len(enc[j]["input_ids"]))
        probs = np.zeros(len(jobs), dtype=np.float32)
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
        best = np.zeros(len(items), dtype=np.float32)
        n_win = np.zeros(len(items), dtype=np.int64)
        for (i, _, _), p in zip(jobs, probs):
            best[i] = max(best[i], p)
            n_win[i] += 1
        return [{"relevancy": round(float(s), 4), "is_relevant": bool(s >= self.thr), "windows": int(n)}
                for s, n in zip(best, n_win)]

    def score(self, query, response):
        return self.score_batch([(query, response)])[0]

