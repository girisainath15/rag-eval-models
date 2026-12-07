"""The four ONNX evaluators behind one batched interface, shared by the web UI and the CLI benchmark.

An item is {"query": str, "chunks": [str, ...], "answer": str}. Every metric returns
{"score", "pass", ...extras} or None when the item lacks the inputs that metric needs.
"pass" is the good outcome: relevant / faithful / no hallucination.
"""
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")              # tokenizers are local; never reach the Hub
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # hides "PyTorch was not found" (torch isn't needed)
for _project in ("relevance-evals", "context-evals", "faithfulness-evals", "hallucination-evals"):
    if str(ROOT / _project) not in sys.path:
        sys.path.insert(0, str(ROOT / _project))

import numpy as np  # noqa: E402

METRICS = {
    "answer_relevance": {
        "label": "Answer relevance", "needs": ("query", "answer"),
        "model": "relevance-evals/export/rel-final", "good": "Relevant", "bad": "Not relevant",
        "help": "Does the answer address the question?",
    },
    "context_relevance": {
        "label": "Context relevance", "needs": ("query", "context"),
        "model": "context-evals/export/ctx-final", "good": "Relevant", "bad": "Not relevant",
        "help": "Does any retrieved chunk contain what is needed to answer? Score = best chunk.",
    },
    "faithfulness": {
        "label": "Faithfulness", "needs": ("context", "answer"),
        "model": "faithfulness-evals/export/faith-final", "good": "Faithful", "bad": "Unfaithful",
        "help": "Is every claim in the answer supported by the context?",
    },
    "hallucination": {
        "label": "Hallucination", "needs": ("context", "answer"), "lower_is_better": True,
        "model": "hallucination-evals/export/hall-final", "good": "No hallucination", "bad": "Hallucinated",
        "help": "Which words of the answer are unsupported? Score = most suspicious token.",
    },
}


FULL_WINDOW_MIN_GB = 14   # "auto": the 8K window needs this much RAM (long contexts peak at 10-14 GB)
SMALL = {"max_len": 2048, "max_batch_tokens": 4096}   # "auto" below that: long contexts peak at ~3 GB
FULL = {"max_len": 0, "max_batch_tokens": 16384}


def memory_budget():
    """(bytes, where): the container memory limit when one is set, else physical RAM."""
    import psutil
    from .system import cgroup_limits
    total, limit = psutil.virtual_memory().total, cgroup_limits()[1]
    return (limit, "container memory limit") if limit and limit < total else (total, "RAM")


def resolve_limits(max_len="auto", max_batch_tokens="auto"):
    """MAX_LEN (token window, 0 = the models' own 8K) and MAX_BATCH_TOKENS (tokens per model call) are numbers or
    "auto" (the default). auto picks the full 8K window and 16384 tokens per call when this server has at least
    FULL_WINDOW_MIN_GB, otherwise a 2048 window and 4096 tokens per call, so a small VM does not run out of memory
    on long contexts. Measured with `python -m app.sizing` on 16 covidQA rows (avg 3.7K tokens) in an 8 GB container:
    OOM-killed at the 8K window, at 4096 windows and at 2048 / 16384; 2.6 GB peak at 2048 / 4096 (app/sizing.json).
    Returns (max_len, max_batch_tokens, reason)."""
    ml, bt = (str(v or "auto").strip().lower() for v in (max_len, max_batch_tokens))
    if ml == "auto" or bt == "auto":
        ram, where = memory_budget()
        gb = ram / 2 ** 30
        pick = FULL if gb >= FULL_WINDOW_MIN_GB else SMALL
        why = f"auto: {gb:.1f} GB {where} {'>=' if pick is FULL else '<'} {FULL_WINDOW_MIN_GB} GB"
    else:
        pick, why = {}, "set explicitly"
    out_ml = pick["max_len"] if ml == "auto" else int(ml)
    out_bt = pick["max_batch_tokens"] if bt == "auto" else int(bt)
    return out_ml, out_bt, why


def has_input(item, field):
    if field == "context":
        return any(c.strip() for c in item.get("chunks") or [])
    return bool((item.get(field) or "").strip())


class Engine:
    def __init__(self, threads=None):
        from ctxeval.infer import ContextScorer
        from faitheval.infer import FaithfulnessScorer
        from halleval.infer import HallucinationScorer
        from releval.infer import RelevanceScorer

        self.threads = int(os.environ.get("ORT_THREADS", "0")) if threads is None else int(threads)
        # Window in tokens (0 = each model's trained window, 7999). Lower = faster and far less memory on
        # long contexts (they are split into overlapping windows) but scores on those rows shift.
        self.max_len, self.max_batch_tokens, self.limits_reason = resolve_limits(
            os.environ.get("MAX_LEN", "auto"), os.environ.get("MAX_BATCH_TOKENS", "auto"))
        print(f"[engine] window {self.max_len or 'models default (7999)'}, {self.max_batch_tokens} tokens per call "
              f"({self.limits_reason})", flush=True)
        # The tokenizers are not safe to call from two threads at once (truncation settings are
        # mutated per call), so every model call goes through this lock.
        self.lock = threading.Lock()
        classes = {"answer_relevance": RelevanceScorer, "context_relevance": ContextScorer,
                   "faithfulness": FaithfulnessScorer, "hallucination": HallucinationScorer}
        self.scorers, self.load_seconds = {}, {}
        for name, cls in classes.items():
            t = time.perf_counter()
            self.scorers[name] = cls(str(ROOT / METRICS[name]["model"]), threads=self.threads,
                                     max_len=self.max_len, max_batch_tokens=self.max_batch_tokens)
            self.load_seconds[name] = round(time.perf_counter() - t, 3)

    # ------------------------------------------------------------------ info
    def info(self):
        import onnxruntime
        out = {}
        for name, meta in METRICS.items():
            s = self.scorers[name]
            out[name] = {**{k: v for k, v in meta.items() if k != "model"},
                         "threshold": round(float(s.thr), 4), "max_len": s.max_len,
                         "base": s.cfg.get("base"), "load_seconds": self.load_seconds[name]}
        return {"metrics": out, "threads": self.threads or "auto (all cores)",
                "cpu_count": os.cpu_count(), "onnxruntime": onnxruntime.__version__,
                "precision": "int8 ONNX", "max_len": self.max_len or "model default",
                "limits_reason": self.limits_reason,
                "max_batch_tokens": self.max_batch_tokens}

    def model_files(self):
        """What is actually deployed: files in each export folder, config, ONNX inputs / outputs."""
        out = {}
        for name, meta in METRICS.items():
            folder, s = ROOT / meta["model"], self.scorers[name]
            sess = getattr(s.sess, "sess", s.sess)
            out[name] = {
                "dir": meta["model"], "model_file": "model.int8.onnx",
                "files": [{"name": p.name, "bytes": p.stat().st_size, "mb": round(p.stat().st_size / 2 ** 20, 2)}
                          for p in sorted(folder.iterdir()) if p.is_file() and not p.name.startswith(".")],
                "config": s.cfg, "threshold": round(float(s.thr), 4), "serve_max_len": s.max_len,
                "vocab_size": len(s.tok), "load_seconds": self.load_seconds[name],
                "inputs": [{"name": i.name, "shape": [str(d) for d in i.shape], "type": i.type} for i in sess.get_inputs()],
                "outputs": [{"name": o.name, "shape": [str(d) for d in o.shape], "type": o.type} for o in sess.get_outputs()],
                "providers": sess.get_providers(),
            }
        return out

    # ------------------------------------------------------------------ public API
    def run(self, items, metrics, explain=False):
        """Score a list of items on the chosen metrics in one batched pass per metric.
        Returns (results, seconds): results[i][metric] is a dict or None (missing input);
        seconds[metric] is pure model time for the whole list."""
        results = [{m: None for m in metrics} for _ in items]
        seconds = {}
        for m in metrics:
            idx = [i for i, it in enumerate(items) if all(has_input(it, f) for f in METRICS[m]["needs"])]
            if not idx:
                seconds[m] = 0.0
                continue
            fn = getattr(self, "_" + m)
            sub = [items[i] for i in idx]
            with self.lock:
                t = time.perf_counter()
                out = fn(sub)
                seconds[m] = time.perf_counter() - t
            for i, r in zip(idx, out):
                results[i][m] = r
        if explain and "faithfulness" in metrics:   # per-sentence breakdown; not part of the timing
            fs = self.scorers["faithfulness"]
            for it, res in zip(items, results):
                if res["faithfulness"] is not None:
                    with self.lock:
                        ex = fs.explain("\n\n".join(it["chunks"]), it["answer"], query=it.get("query", ""))
                    res["faithfulness"]["sentences"] = ex["sentences"]
        return results, seconds

    # ------------------------------------------------------------------ metrics
    def _answer_relevance(self, items):
        rs = self.scorers["answer_relevance"]
        res = rs.score_batch([(it["query"], it["answer"]) for it in items])
        return [{"score": r["relevancy"], "pass": bool(r["is_relevant"]), "windows": r["windows"]} for r in res]

    def _context_relevance(self, items):
        """All chunks of all items in one batch, then the same per-item summary as score_chunks()."""
        cs = self.scorers["context_relevance"]
        flat, owner = [], []
        for i, it in enumerate(items):
            for c in it["chunks"]:
                flat.append((it["query"], c))
                owner.append(i)
        per = [[] for _ in items]
        for i, r in zip(owner, cs.score_batch(flat)):
            per[i].append(r["context_relevance"])
        out = []
        for s in per:
            a = np.asarray(s, dtype=np.float64)
            out.append({"score": round(float(a.max()), 4), "pass": bool(a.max() >= cs.thr),
                        "mean": round(float(a.mean()), 4),
                        "relevant_fraction": round(float((a >= cs.thr).mean()), 4),
                        "best_chunk": int(a.argmax()), "chunks": [round(float(x), 4) for x in a]})
        return out

    def _faithfulness(self, items):
        fs = self.scorers["faithfulness"]
        res = fs.score_batch([("\n\n".join(it["chunks"]), it["answer"], it.get("query", "")) for it in items])
        return [{"score": round(float(r["faithfulness"]), 4), "pass": bool(r["is_faithful"]),
                 "mode": r["mode"], "windows": int(r["windows"]),
                 **({"sentences": r["sentences"]} if "sentences" in r else {})} for r in res]

    def _hallucination(self, items):
        """Batched version of HallucinationScorer.detect(): every window of every item goes through the
        model in one length-sorted batch instead of one ONNX call per item. Same math as detect()."""
        from halleval.light import merge_spans, premise
        hs = self.scorers["hallucination"]
        encs, owner = [], []
        for i, it in enumerate(items):
            context, answer, query = "\n\n".join(it["chunks"]), it["answer"], it.get("query", "")
            for w in hs._windows(query, context, answer):
                encs.append(hs._encode(premise(query, w), answer))
                owner.append(i)
        grouped = [[] for _ in items]
        for i, pr in zip(owner, hs._token_probs(encs)):
            grouped[i].append(pr)
        out = []
        for it, g in zip(items, grouped):
            probs, offs = g[0]
            for p, _ in g[1:]:
                if len(p) == len(probs):
                    probs = np.minimum(probs, p)   # a token is supported if ANY window supports it
            spans = merge_spans(it["answer"], offs, probs, hs.thr)
            score = float(probs.max()) if len(probs) else 0.0
            out.append({"score": round(score, 4), "pass": not (score >= hs.thr),
                        "spans": spans, "windows": len(g)})
        return out
