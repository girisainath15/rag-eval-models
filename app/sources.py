"""Where evaluation rows come from: uploaded files (CSV / TSV / JSONL / JSON) and the HaluBench sample.

Every row is normalised to {"id", "query", "chunks": [str], "answer", "label": 1|0|None, "source"}.
label 1 = the answer is grounded in the context (faithful), 0 = it is not.
"""
import csv
import io
import json
import os
import random
import sys
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"          # sample datasets live in the repo (see samples/README.md)
MAX_ROWS = int(os.environ.get("MAX_ROWS", "50000"))

ALIASES = {
    "query": ("query", "question", "user_input", "input", "prompt", "q", "user_query"),
    "context": ("context", "contexts", "retrieved_contexts", "passage", "passages", "documents", "docs",
                "chunks", "retrieved_chunks", "reference", "knowledge", "evidence"),
    "answer": ("answer", "response", "output", "generation", "completion", "prediction", "model_answer",
               "llm_answer"),
    "label": ("label", "gold_label", "is_faithful", "faithful", "grounded", "is_grounded",
              "hallucinated", "is_hallucinated", "has_hallucination"),
    "source": ("source_ds", "source", "dataset", "subset", "category", "domain", "task", "task_type"),
    "id": ("id", "row_id", "uid", "example_id", "qid"),
}
INVERTED_LABELS = {"hallucinated", "is_hallucinated", "has_hallucination"}   # 1 there means NOT grounded
POSITIVE = {"1", "1.0", "true", "pass", "yes", "y", "faithful", "supported", "grounded", "correct", "consistent"}
NEGATIVE = {"0", "0.0", "false", "fail", "no", "n", "unfaithful", "hallucinated", "hallucination",
            "unsupported", "incorrect", "inconsistent"}


# ---------------------------------------------------------------- normalisation

def _key(name):
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def detect_columns(keys):
    """Map our fields to the file's column names (first alias that exists wins)."""
    norm = {_key(k): k for k in keys}
    found = {}
    for field, aliases in ALIASES.items():
        for a in aliases:
            if a in norm and norm[a] not in found.values():
                found[field] = norm[a]
                break
    return found


def parse_label(value, inverted=False):
    if value is None:
        return None
    if isinstance(value, bool):
        v = int(value)
    else:
        s = str(value).strip().lower()
        if s in POSITIVE:
            v = 1
        elif s in NEGATIVE:
            v = 0
        else:
            return None
    return 1 - v if inverted else v


def to_chunks(value):
    """A context may be a string, a list of strings, a list of {"text"|"content"|"page_content"} dicts,
    or (in CSV) a JSON-encoded list."""
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                return to_chunks(json.loads(s))
            except ValueError:
                pass
        return [s] if s else []
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, (list, tuple)):
        out = []
        for c in value:
            if isinstance(c, dict):
                c = c.get("text") or c.get("content") or c.get("page_content") or c.get("passage") or ""
            c = str(c).strip()
            if c:
                out.append(c)
        return out
    s = str(value).strip()
    return [s] if s else []


def normalise(records):
    """records: list of dicts from any file format -> (rows, columns, warnings)."""
    keys = []
    for r in records[:200]:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    cols = detect_columns(keys)
    warnings = []
    if "answer" not in cols and "context" not in cols:
        raise ValueError(f"No answer or context column found. Columns in the file: {', '.join(map(str, keys)) or 'none'}. "
                         "Expected e.g. query / context / answer (aliases: question, passage, response, ...).")
    for field, effect in (("query", "answer relevance and context relevance will be skipped"),
                          ("context", "context relevance, faithfulness and hallucination will be skipped"),
                          ("answer", "answer relevance, faithfulness and hallucination will be skipped")):
        if field not in cols:
            warnings.append(f"No {field} column: {effect}.")
    inverted = _key(cols.get("label", "")) in INVERTED_LABELS
    rows, skipped, bad_labels = [], 0, 0
    for i, r in enumerate(records):
        row = {
            "id": str(r.get(cols["id"])) if "id" in cols and r.get(cols["id"]) not in (None, "") else str(i + 1),
            "query": str(r.get(cols["query"]) or "").strip() if "query" in cols else "",
            "chunks": to_chunks(r.get(cols["context"])) if "context" in cols else [],
            "answer": str(r.get(cols["answer"]) or "").strip() if "answer" in cols else "",
            "label": parse_label(r.get(cols["label"]), inverted) if "label" in cols else None,
            "source": str(r.get(cols["source"]) or "").strip() if "source" in cols else "",
        }
        if "label" in cols and row["label"] is None and r.get(cols["label"]) not in (None, ""):
            bad_labels += 1
        if not row["answer"] and not row["chunks"]:
            skipped += 1
            continue
        rows.append(row)
    if skipped:
        warnings.append(f"{skipped} row(s) skipped: no answer and no context.")
    if bad_labels:
        warnings.append(f"{bad_labels} label value(s) not understood (use 1/0, true/false or PASS/FAIL); left empty.")
    if inverted:
        warnings.append(f"Label column '{cols['label']}' is read as 1 = hallucinated, so it is flipped to 1 = grounded.")
    if len(rows) > MAX_ROWS:
        warnings.append(f"Only the first {MAX_ROWS:,} of {len(rows):,} rows were kept (MAX_ROWS).")
        rows = rows[:MAX_ROWS]
    if not rows:
        raise ValueError("The file has no usable rows.")
    return rows, cols, warnings


def parse_file(filename, raw):
    """Bytes of an uploaded file -> list of record dicts."""
    text = raw.decode("utf-8-sig", errors="replace")
    name = filename.lower()
    stripped = text.lstrip()
    if name.endswith((".jsonl", ".ndjson")) or (not name.endswith((".json", ".csv", ".tsv", ".txt"))
                                                 and stripped.startswith("{") and "\n{" in stripped):
        out = []
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError as e:
                    raise ValueError(f"Line {n} is not valid JSON: {e}") from None
        return [r for r in out if isinstance(r, dict)]
    if name.endswith(".json") or stripped.startswith(("[", "{")):
        data = json.loads(text)
        if isinstance(data, dict):
            for k in ("data", "rows", "examples", "items", "records"):
                if isinstance(data.get(k), list):
                    data = data[k]
                    break
            else:
                data = [data]
        return [r for r in data if isinstance(r, dict)]
    if name.endswith((".xlsx", ".xls", ".parquet")):
        raise ValueError("Excel / Parquet are not supported: export the sheet as CSV or JSONL.")
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    # Standard quoting ("..." with "" escapes, newlines allowed inside quotes). Only the delimiter is
    # guessed, from the header line: csv.Sniffer misreads long quoted passages and shifts columns.
    header = text.split("\n", 1)[0]
    delim = "\t" if name.endswith(".tsv") else max(",\t;|", key=header.count) if not name.endswith(".csv") else ","
    if name.endswith(".csv") and header.count(",") == 0 and max(header.count(d) for d in "\t;|") > 0:
        delim = max("\t;|", key=header.count)
    rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delim))
    if rows and None in rows[0]:
        raise ValueError("Rows have more fields than the header: check the delimiter and quoting of the CSV.")
    return rows


# ---------------------------------------------------------------- loaded datasets (in memory)

class Dataset:
    def __init__(self, name, origin, rows, columns, warnings=None, meta=None):
        self.id = uuid.uuid4().hex[:10]
        self.name, self.origin, self.rows = name, origin, rows
        self.columns, self.warnings, self.meta = columns, warnings or [], meta or {}
        self.created = time.time()

    def stats(self):
        n = len(self.rows)
        avg = lambda f: round(sum(f(r) for r in self.rows) / max(1, n))  # noqa: E731
        sources = defaultdict(int)
        for r in self.rows:
            if r["source"]:
                sources[r["source"]] += 1
        return {
            "rows": n,
            "with_query": sum(1 for r in self.rows if r["query"]),
            "with_context": sum(1 for r in self.rows if r["chunks"]),
            "with_answer": sum(1 for r in self.rows if r["answer"]),
            "labelled": sum(1 for r in self.rows if r["label"] is not None),
            "avg_chars": {"query": avg(lambda r: len(r["query"])),
                          "context": avg(lambda r: sum(len(c) for c in r["chunks"])),
                          "answer": avg(lambda r: len(r["answer"]))},
            "avg_chunks": round(sum(len(r["chunks"]) for r in self.rows) / max(1, n), 2),
            "sources": dict(sorted(sources.items(), key=lambda kv: -kv[1])),
        }

    def summary(self, preview=5):
        return {"id": self.id, "name": self.name, "origin": self.origin, "columns": self.columns,
                "warnings": self.warnings, "meta": self.meta, "stats": self.stats(),
                "preview": self.rows[:preview]}


class DatasetStore:
    def __init__(self, keep=20):
        self.items, self.keep, self.lock = OrderedDict(), keep, threading.Lock()

    def add(self, ds):
        with self.lock:
            self.items[ds.id] = ds
            while len(self.items) > self.keep:
                self.items.popitem(last=False)
        return ds

    def get(self, ds_id):
        return self.items.get(ds_id)


# ---------------------------------------------------------------- HaluBench sample (downloaded on demand)

HALUBENCH = {
    "id": "halubench", "title": "HaluBench",
    "hf_id": "PatronusAI/HaluBench", "url": "https://huggingface.co/datasets/PatronusAI/HaluBench",
    "description": "14,900 RAG answers labelled PASS (faithful) / FAIL (hallucinated), from six sources: "
                   "HaluEval, RAGTruth, FinanceBench, DROP, CovidQA, PubMedQA. Unseen by these models' training "
                   "(except the HaluEval / RAGTruth parts, which overlap the training sources).",
}
PARQUET_URL = "https://huggingface.co/datasets/PatronusAI/HaluBench/resolve/main/data/test-00000-of-00001.parquet"


class HaluBench:
    """HaluBench ships in the repo as samples/halubench.jsonl, so normally nothing is downloaded.
    If that file is missing, the original Parquet file (7.5 MB) is fetched from the Hugging Face Hub
    and converted; that fallback needs `pip install pyarrow`."""

    def __init__(self):
        self.path = SAMPLES / "halubench.jsonl"
        self.lock = threading.Lock()
        self.state = {"status": "ready" if self.path.exists() else "missing", "done": 0, "total": 0, "error": None}
        self._rows = None

    def status(self):
        st = dict(self.state)
        if st["status"] == "ready":
            rows = self.rows()
            sources = defaultdict(list)
            for r in rows:
                sources[r["source"]].append(r)
            st.update(total=len(rows), done=len(rows), sources={
                k: {"rows": len(v), "hallucinated": sum(r["label"] == 0 for r in v),
                    "median_context_chars": sorted(len(r["context"]) for r in v)[len(v) // 2]}
                for k, v in sorted(sources.items())})
        return {**HALUBENCH, **st}

    def start_download(self):
        with self.lock:
            if self.state["status"] in ("downloading", "ready"):
                return
            self.state = {"status": "downloading", "done": 0, "total": 0, "error": None}
        threading.Thread(target=self._download, daemon=True).start()

    def _download(self):
        try:
            try:
                import pyarrow.parquet as pq
            except ImportError:
                raise RuntimeError("samples/halubench.jsonl is missing and pyarrow is not installed. Restore the file "
                                   "with `git checkout samples/halubench.jsonl`, or `pip install pyarrow` to "
                                   "re-download it.") from None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            raw = self.path.with_suffix(".parquet.part")
            req = urllib.request.Request(PARQUET_URL, headers={"User-Agent": "rag-eval-ui"})
            with urllib.request.urlopen(req, timeout=120) as r, open(raw, "wb") as f:
                self.state["total"] = int(r.headers.get("Content-Length") or 0)
                while chunk := r.read(1 << 16):
                    f.write(chunk)
                    self.state["done"] += len(chunk)
            table = pq.read_table(raw).to_pylist()
            raw.unlink()
            out = []
            for i, r in enumerate(table):
                lab = str(r.get("label") or "").upper()
                if lab in ("PASS", "FAIL"):
                    out.append({"id": r.get("id") or str(i), "query": r.get("question") or "",
                                "context": r.get("passage") or "", "answer": r.get("answer") or "",
                                "label": int(lab == "PASS"), "source": r.get("source_ds") or ""})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".part")
            with open(tmp, "w", encoding="utf-8") as f:
                for r in out:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
            self._rows = None
            self.state = {"status": "ready", "done": len(out), "total": len(out), "error": None}
        except Exception as e:  # noqa: BLE001 - surfaced in the UI
            self.state = {"status": "error", "done": self.state.get("done", 0), "total": self.state.get("total", 0),
                          "error": f"{type(e).__name__}: {e}"}

    def rows(self):
        if self._rows is None:
            with open(self.path, encoding="utf-8") as f:
                self._rows = [json.loads(line) for line in f if line.strip()]
        return self._rows

    def sample(self, n, sources=None, seed=13, balanced=True):
        rows = [r for r in self.rows() if not sources or r["source"] in sources]
        rng = random.Random(seed)
        if balanced:   # round-robin over sources so short and long contexts are both represented
            by = defaultdict(list)
            for r in rows:
                by[r["source"]].append(r)
            for v in by.values():
                rng.shuffle(v)
            picked, queues = [], [v for _, v in sorted(by.items())]
            while len(picked) < n and any(queues):
                for q in queues:
                    if q and len(picked) < n:
                        picked.append(q.pop())
        else:
            picked = rng.sample(rows, min(n, len(rows)))
        return [{"id": r["id"], "query": r["query"], "chunks": to_chunks(r["context"]), "answer": r["answer"],
                 "label": r["label"], "source": r["source"]} for r in picked]
