"""Background evaluation jobs: one worker thread runs jobs one at a time (so speed numbers are not
distorted by two jobs competing for the CPU), in batches, recording timing as it goes."""
import csv
import io
import json
import queue
import threading
import time
import uuid
from collections import OrderedDict, defaultdict

import numpy as np

from .engine import METRICS

FLAG_FILTERS = ("any_fail", "all_pass", "answer_relevance", "context_relevance", "faithfulness",
                "hallucination", "faithfulness_vs_label", "hallucination_vs_label")


def roc_auc(scores, labels):
    """Mann-Whitney AUC with tie handling; None when only one class is present."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = np.empty(len(s))
    ranks[s.argsort(kind="mergesort")] = np.arange(1, len(s) + 1)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, weights=ranks) / counts)[inv]
    return round(float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)), 4)


def pct(values, q):
    return round(float(np.percentile(values, q)) * 1000, 1) if values else None


class Job:
    def __init__(self, dataset, metrics, batch_size, limit=None, name=None):
        self.id = uuid.uuid4().hex[:10]
        self.dataset = dataset
        self.rows = dataset.rows[:limit] if limit else dataset.rows
        self.name = name or dataset.name
        self.metrics = [m for m in METRICS if m in metrics]
        self.batch_size = max(1, int(batch_size))
        self.results = [None] * len(self.rows)
        self.status, self.error = "queued", None
        self.done = 0
        self.created, self.started, self.finished = time.time(), None, None
        self.elapsed = 0.0
        self.metric_seconds = {m: 0.0 for m in self.metrics}
        self.batch_seconds = []
        self.cancel_requested = False
        self._summary = None
        self.samples = []   # (cpu %, cores busy, rss MB) while this job runs, from the system monitor
        n = max(1, len(self.rows))
        self.input_chars = {"query": round(sum(len(r["query"]) for r in self.rows) / n),
                            "context": round(sum(sum(len(c) for c in r["chunks"]) for r in self.rows) / n),
                            "answer": round(sum(len(r["answer"]) for r in self.rows) / n),
                            "chunks": round(sum(len(r["chunks"]) for r in self.rows) / n, 2)}

    # ------------------------------------------------------------------ progress / speed
    def progress(self):
        n, done, el = len(self.rows), self.done, self.elapsed
        rate = done / el if el > 0 else None
        speed = {
            "rows_per_sec": round(rate, 2) if rate else None,
            "ms_per_row": round(1000 * el / done, 2) if done else None,
            "eta_seconds": round((n - done) / rate, 1) if rate and self.status == "running" else None,
            "per_metric": {m: {"seconds": round(s, 3),
                               "rows_per_sec": round(done / s, 2) if s > 0 else None,
                               "ms_per_row": round(1000 * s / done, 2) if done else None,
                               "share": round(s / sum(self.metric_seconds.values()), 4)
                               if sum(self.metric_seconds.values()) > 0 else None}
                           for m, s in self.metric_seconds.items()},
            "batch_ms_p50": pct(self.batch_seconds, 50),
            "batch_ms_p95": pct(self.batch_seconds, 95),
            "batches": len(self.batch_seconds),
        }
        res = None
        if self.samples:
            cpu = [c for c, _, _ in self.samples]
            res = {"cpu_avg": round(sum(cpu) / len(cpu), 1), "cpu_peak": round(max(cpu), 1),
                   "cores_avg": round(sum(k for _, k, _ in self.samples) / len(self.samples), 2),
                   "rss_peak_mb": round(max(r for _, _, r in self.samples), 1), "samples": len(self.samples)}
        return {"id": self.id, "name": self.name, "dataset_id": self.dataset.id, "status": self.status,
                "error": self.error, "metrics": self.metrics, "batch_size": self.batch_size,
                "rows": n, "done": done, "elapsed": round(el, 3), "created": self.created,
                "started": self.started, "finished": self.finished, "speed": speed,
                "input": self.input_chars, "resources": res,
                "has_labels": any(r["label"] is not None for r in self.rows),
                "has_sources": any(r["source"] for r in self.rows)}

    # ------------------------------------------------------------------ summary of scores
    def summary(self):
        if self._summary is not None:
            return self._summary
        pairs = [(row, res) for row, res in zip(self.rows, self.results) if res is not None]
        out = {"metrics": {}, "labels": {}, "by_source": []}
        for m in self.metrics:
            vals = [res[m] for _, res in pairs if res.get(m)]
            if not vals:
                out["metrics"][m] = {"n": 0}
                continue
            scores = [v["score"] for v in vals]
            out["metrics"][m] = {"n": len(vals), "mean": round(float(np.mean(scores)), 4),
                                 "median": round(float(np.median(scores)), 4),
                                 "pass_rate": round(sum(v["pass"] for v in vals) / len(vals), 4)}
        for m in ("faithfulness", "hallucination"):   # agreement with label (1 = grounded)
            if m not in self.metrics:
                continue
            lab = [(row["label"], res[m]) for row, res in pairs if row["label"] is not None and res.get(m)]
            if not lab:
                continue
            y = [a for a, _ in lab]
            ok = [int(v["pass"]) for _, v in lab]
            sign = -1 if METRICS[m].get("lower_is_better") else 1
            bad = [i for i, a in enumerate(y) if a == 0]
            good = [i for i, a in enumerate(y) if a == 1]
            out["labels"][m] = {
                "n": len(lab), "accuracy": round(sum(p == a for p, a in zip(ok, y)) / len(y), 4),
                "auc": roc_auc([sign * v["score"] for _, v in lab], y),
                "caught": round(sum(1 - ok[i] for i in bad) / len(bad), 4) if bad else None,
                "false_alarms": round(sum(1 - ok[i] for i in good) / len(good), 4) if good else None,
                "positives": len(good), "negatives": len(bad)}
        groups = defaultdict(list)
        for row, res in pairs:
            if row["source"]:
                groups[row["source"]].append((row, res))
        for src, items in sorted(groups.items()):
            g = {"source": src, "n": len(items), "metrics": {}}
            labelled = [r["label"] for r, _ in items if r["label"] is not None]
            if labelled:
                g["grounded_rate"] = round(sum(labelled) / len(labelled), 4)
            for m in self.metrics:
                vals = [(r, res[m]) for r, res in items if res.get(m)]
                if vals:
                    e = {"mean": round(float(np.mean([v["score"] for _, v in vals])), 4),
                         "pass_rate": round(sum(v["pass"] for _, v in vals) / len(vals), 4)}
                    lv = [(r["label"], v["pass"]) for r, v in vals if r["label"] is not None]
                    if lv and m in ("faithfulness", "hallucination"):
                        e["accuracy"] = round(sum(int(p) == a for a, p in lv) / len(lv), 4)
                    g["metrics"][m] = e
            g["avg_context_chars"] = round(sum(sum(len(c) for c in r["chunks"]) for r, _ in items) / len(items))
            out["by_source"].append(g)
        if self.status in ("done", "cancelled", "error"):
            self._summary = out
        return out

    # ------------------------------------------------------------------ table
    def _matches(self, i, flag, text):
        row, res = self.rows[i], self.results[i]
        if text:
            hay = " ".join([row["query"], row["answer"], " ".join(row["chunks"]), row["id"], row["source"]]).lower()
            if text not in hay:
                return False
        if not flag:
            return True
        if res is None:
            return False
        verdicts = [res[m]["pass"] for m in self.metrics if res.get(m)]
        if flag == "any_fail":
            return not all(verdicts)
        if flag == "all_pass":
            return bool(verdicts) and all(verdicts)
        if flag in METRICS:
            return bool(res.get(flag)) and not res[flag]["pass"]
        if flag.endswith("_vs_label"):
            m = flag[: -len("_vs_label")]
            return row["label"] is not None and bool(res.get(m)) and int(res[m]["pass"]) != row["label"]
        return True

    def table(self, offset=0, limit=50, q="", flag="", sort="index", order="asc"):
        text = (q or "").strip().lower()
        idx = [i for i in range(len(self.rows)) if self._matches(i, flag, text)]
        if sort in METRICS:
            have = [i for i in idx if self.results[i] and self.results[i].get(sort)]
            missing = [i for i in idx if not (self.results[i] and self.results[i].get(sort))]
            have.sort(key=lambda i: self.results[i][sort]["score"], reverse=(order == "desc"))
            idx = have + missing
        elif sort in ("label", "source", "id"):
            idx.sort(key=lambda i: (self.rows[i][sort] is None, self.rows[i][sort] or ""), reverse=(order == "desc"))
        elif order == "desc":
            idx.reverse()
        page = idx[offset: offset + limit]
        return {"total": len(idx), "offset": offset, "limit": limit,
                "rows": [self.row(i, brief=True) for i in page]}

    def row(self, i, brief=False):
        r, res = self.rows[i], self.results[i]
        cut = (lambda s, n: s if len(s) <= n else s[:n] + "…") if brief else (lambda s, n: s)
        out = {"index": i, "id": r["id"], "query": cut(r["query"], 280), "answer": cut(r["answer"], 320),
               "label": r["label"], "source": r["source"], "n_chunks": len(r["chunks"]),
               "context_chars": sum(len(c) for c in r["chunks"])}
        if brief:
            out["context"] = cut(" ⏐ ".join(r["chunks"]), 320)
            out["scores"] = None if res is None else {m: (None if not res.get(m) else
                                                          {"score": res[m]["score"], "pass": res[m]["pass"]})
                                                      for m in self.metrics}
        else:
            out["chunks"] = r["chunks"]
            out["results"] = res
        return out

    # ------------------------------------------------------------------ export
    def export_csv(self):
        buf = io.StringIO()
        cols = ["id", "query", "context", "answer", "label", "source"]
        for m in self.metrics:
            cols += [m, f"{m}_pass"]
        if "context_relevance" in self.metrics:
            cols += ["context_relevance_mean", "context_relevance_chunks"]
        if "hallucination" in self.metrics:
            cols += ["hallucinated_spans"]
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for row, res in zip(self.rows, self.results):
            d = {"id": row["id"], "query": row["query"], "context": "\n\n".join(row["chunks"]),
                 "answer": row["answer"], "label": "" if row["label"] is None else row["label"],
                 "source": row["source"]}
            for m in self.metrics:
                v = (res or {}).get(m)
                d[m], d[f"{m}_pass"] = (v["score"], v["pass"]) if v else ("", "")
            cr = (res or {}).get("context_relevance")
            if "context_relevance" in self.metrics:
                d["context_relevance_mean"] = cr["mean"] if cr else ""
                d["context_relevance_chunks"] = json.dumps(cr["chunks"]) if cr else ""
            h = (res or {}).get("hallucination")
            if "hallucination" in self.metrics:
                d["hallucinated_spans"] = " | ".join(s["text"] for s in h["spans"]) if h else ""
            w.writerow(d)
        return buf.getvalue()

    def export_jsonl(self):
        return "".join(json.dumps({**row, "results": res}, ensure_ascii=False) + "\n"
                       for row, res in zip(self.rows, self.results))


class JobManager:
    def __init__(self, engine, keep=30):
        self.engine, self.keep = engine, keep
        self.jobs = OrderedDict()
        self.queue = queue.Queue()
        self.current = None
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, dataset, metrics, batch_size, limit=None, name=None):
        job = Job(dataset, metrics, batch_size, limit, name)
        if not job.metrics:
            raise ValueError("Pick at least one metric.")
        self.jobs[job.id] = job
        while len(self.jobs) > self.keep:
            old = next(iter(self.jobs))
            if self.jobs[old].status in ("queued", "running"):
                break
            self.jobs.pop(old)
        self.queue.put(job)
        return job

    def get(self, job_id):
        return self.jobs.get(job_id)

    def on_sample(self, s):
        """System-monitor listener: attribute CPU / memory samples to the job that is running."""
        job = self.current
        if job is not None and job.status == "running":
            job.samples.append((s["cpu"], s["cores_busy"], s["rss_mb"]))

    def cancel(self, job_id):
        job = self.jobs.get(job_id)
        if job and job.status in ("queued", "running"):
            job.cancel_requested = True
            if job.status == "queued":
                job.status = "cancelled"
        return job

    def _worker(self):
        while True:
            job = self.queue.get()
            if job.status == "cancelled":
                continue
            try:
                self.run(job)
            except Exception as e:  # noqa: BLE001 - surfaced in the UI
                job.status, job.error = "error", f"{type(e).__name__}: {e}"
                job.finished = time.time()

    def run(self, job, on_batch=None):
        job.status, job.started = "running", time.time()
        self.current = job
        t0 = time.perf_counter()
        bs = job.batch_size
        for start in range(0, len(job.rows), bs):
            if job.cancel_requested:
                job.status = "cancelled"
                break
            batch = job.rows[start: start + bs]
            tb = time.perf_counter()
            res, secs = self.engine.run(batch, job.metrics)
            job.batch_seconds.append(time.perf_counter() - tb)
            job.results[start: start + len(batch)] = res
            for m, s in secs.items():
                job.metric_seconds[m] += s
            job.done += len(batch)
            job.elapsed = time.perf_counter() - t0
            if on_batch:
                on_batch(job)
        if job.status == "running":
            job.status = "done"
        job.elapsed = time.perf_counter() - t0
        job.finished = time.time()
        self.current = None
        return job
