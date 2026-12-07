"""Fast context-relevance scoring with ONNX Runtime (no torch needed).

    from ctxeval.infer import ContextScorer
    cs = ContextScorer("export/ctx-ettin32")
    cs.score("How do I reset my password?", "<one retrieved chunk or the whole joined context>")
    cs.score_chunks("How do I reset my password?", ["<chunk 1>", "<chunk 2>", "<chunk 3>"])

CLI: python scripts/infer.py --model export/ctx-ettin32 --query "..." --context "..."
     python scripts/infer.py --model export/ctx-ettin32 --query "..." --chunks chunks.json
"""
import json
import os

import numpy as np


class ContextScorer:
    def __init__(self, model_dir, quantized=True, threads=0, max_len=0, max_batch_tokens=16384):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.cfg = json.load(open(os.path.join(model_dir, "ctx_config.json")))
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

    def _windows(self, query, context):
        """Fits in the window -> one pass. Longer -> overlapping windows, max score wins
        (a context is relevant if ANY part of it answers the question)."""
        q_len = len(self.tok(query, add_special_tokens=True)["input_ids"])
        budget = self.max_len - q_len - 2
        enc = self.tok(context, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        if len(offs) <= budget or budget < 64:
            return [context]
        stride, out = int(budget * 0.8), []
        for s in range(0, len(offs), stride):
            e = min(s + budget, len(offs))
            out.append(context[offs[s][0]:offs[e - 1][1]])
            if e == len(offs):
                break
        return out

    def _probs(self, jobs):
        enc = [self.tok(q, c, truncation="only_second", max_length=self.max_len) for q, c in jobs]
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
        return probs

    def score_batch(self, items):
        """items: list of (question, context). One score per item."""
        jobs, owner = [], []
        for i, (q, c) in enumerate(items):
            for w in self._windows(q, c):
                jobs.append((q, w))
                owner.append(i)
        probs = self._probs(jobs)
        best = np.zeros(len(items), dtype=np.float32)
        n_win = np.zeros(len(items), dtype=np.int64)
        for i, p in zip(owner, probs):
            best[i] = max(best[i], p)
            n_win[i] += 1
        return [{"context_relevance": round(float(s), 4), "is_relevant": bool(s >= self.thr), "windows": int(n)}
                for s, n in zip(best, n_win)]

    def score(self, query, context):
        return self.score_batch([(query, context)])[0]

    def score_chunks(self, query, chunks, threshold=None):
        """Score each retrieved chunk separately (one batched call) and summarise the set:
          max               best chunk's score -> did retrieval find ANYTHING useful?
          relevant_fraction share of chunks above threshold -> how much of the context is noise?
          best_chunk        index of the most relevant chunk
        """
        thr = self.thr if threshold is None else threshold
        res = self.score_batch([(query, c) for c in chunks])
        s = np.array([r["context_relevance"] for r in res]) if res else np.zeros(0)
        return {
            "max": round(float(s.max()), 4) if len(s) else 0.0,
            "mean": round(float(s.mean()), 4) if len(s) else 0.0,
            "relevant_fraction": round(float((s >= thr).mean()), 4) if len(s) else 0.0,
            "best_chunk": int(s.argmax()) if len(s) else -1,
            "any_relevant": bool(len(s) and s.max() >= thr),
            "chunks": res,
        }
