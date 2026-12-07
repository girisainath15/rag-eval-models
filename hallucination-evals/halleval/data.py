"""Hallucination-span data.

Task: mark WHICH characters of a response are not supported by the context.
Record: {"query", "context", "response",
         "spans": [[start, end], ...]  hallucinated char spans in the response
                  ([] = checked and clean; None = response is hallucinated somewhere but
                   the location is unknown -> only the teacher can label its tokens),
         "label": 1 if hallucinated anywhere else 0,
         "source", "split"}
"""
import hashlib
import json
import os
import random
import re
import urllib.request


def rec(query, context, response, spans, label, source, split="train"):
    return {"query": query or "", "context": context, "response": response,
            "spans": spans, "label": int(label), "source": source, "split": split}


# ----------------------------------------------------------------- sources

def convert_ragtruth(responses, sources, max_chars):
    """RAGTruth: real LLM RAG outputs with human-annotated hallucination spans (QA, summary,
    data-to-text). Keeps RAGTruth's own train/test split so test numbers compare to published work."""
    src = {s["source_id"]: s for s in sources}
    for r in responses:
        if r.get("quality") in ("incorrect_refusal", "truncated"):
            continue
        s = src.get(r["source_id"])
        if s is None:
            continue
        ctx, resp = s.get("prompt") or "", r.get("response") or ""
        if not resp.strip() or len(ctx) + len(resp) > max_chars:
            continue
        spans = set()
        for lab in r.get("labels") or []:
            st, en, txt = int(lab.get("start", 0)), int(lab.get("end", 0)), lab.get("text") or ""
            if txt and resp[st:en] != txt:  # repair drifted offsets
                k = resp.find(txt)
                if k < 0:
                    continue
                st, en = k, k + len(txt)
            if en > st:
                spans.add((st, en))
        spans = [list(x) for x in sorted(spans)]
        row = rec("", ctx, resp, spans, int(bool(spans)), f"ragtruth/{s.get('task_type', 'NA')}")
        row["_official"] = "test" if r.get("split") == "test" else "train"
        row["_doc"] = str(r["source_id"])
        yield row


def convert_halueval(config, rows, max_chars):
    """HaluEval: correct output (clean -> spans []) and hallucinated output (location unknown ->
    spans None; only usable with a teacher, which marks where the hallucination is)."""
    for r in rows:
        if config == "qa":
            q, ctx, pos, neg = r["question"], r["knowledge"], r["right_answer"], r["hallucinated_answer"]
        elif config == "summarization":
            q, ctx, pos, neg = "", r["document"], r["right_summary"], r["hallucinated_summary"]
        elif config == "dialogue":
            q, ctx = "", f"{r['knowledge']}\nDialogue: {r['dialogue_history']}"
            pos, neg = r["right_response"], r["hallucinated_response"]
        else:
            raise ValueError(config)
        if len(ctx) > max_chars:
            continue
        yield rec(q, ctx, pos, [], 0, f"halueval/{config}")
        yield rec(q, ctx, neg, None, 1, f"halueval/{config}")


def add_perturbations(records, rate, rng):
    """Change one number / entity, or add a negation, in a CLEAN response: the edited characters
    are an exact hallucination span. Inherits the source row's split (added after splitting)."""
    from .perturb import perturb
    out = []
    for r in records:
        if r["spans"] != [] or rng.random() > rate:
            continue
        res = perturb(r["response"], r["context"], rng)
        if res is not None:
            row = rec(r["query"], r["context"], res[0], res[1], 1, f"perturb/{res[2]}", r["split"])
            out.append(row)
    return out


# ----------------------------------------------------------------- split

def family(source):
    return (source or "?").split("/")[0]


def length_bucket(chars):
    return "short" if chars < 800 else "medium" if chars < 3000 else "long"


def group_key(r):
    """Same document -> same group (RAGTruth has 6 responses per document)."""
    if r.get("_doc"):
        return "doc-" + r["_doc"]
    norm = re.sub(r"\s+", " ", (r["context"] or "").lower()).strip()[:2000]
    return hashlib.md5((norm + "|" + (r.get("query") or "").lower()).encode("utf-8")).hexdigest()


def row_stratum(r):
    return (family(r.get("source")), int(r["label"]), length_bucket(len(r["context"]) + len(r["response"])))


def group_split(records, dev, test, seed):
    """Grouped (by document) and stratified (dataset x label mix x length) split."""
    groups = {}
    for r in records:
        groups.setdefault(group_key(r), []).append(r)
    strata = {}
    for g, rows in groups.items():
        labels = {r["label"] for r in rows}
        comp = "mix" if len(labels) == 2 else str(labels.pop())
        key = (family(rows[0]["source"]), comp,
               length_bucket(max(len(r["context"]) + len(r["response"]) for r in rows)))
        strata.setdefault(key, []).append(g)
    rng = random.Random(seed)
    for key in sorted(strata):
        gs = sorted(strata[key])
        rng.shuffle(gs)
        n = len(gs)
        n_test, n_dev = int(round(n * test)), int(round(n * dev))
        if n >= 3:
            n_test = max(1, n_test) if test > 0 else 0
            n_dev = max(1, n_dev) if dev > 0 else 0
        for i, g in enumerate(gs):
            sp = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
            for r in groups[g]:
                r["split"] = sp


def assign_splits(records, dev=0.05, test=0.05, seed=13):
    """RAGTruth: official test stays test; its official train is split into train/dev by document.
    Everything else: grouped + stratified train/dev/test."""
    rt_test = [r for r in records if r.get("_official") == "test"]
    rt_train = [r for r in records if r.get("_official") == "train"]
    other = [r for r in records if "_official" not in r]
    for r in rt_test:
        r["split"] = "test"
    group_split(rt_train, dev=0.1, test=0.0, seed=seed)
    group_split(other, dev=dev, test=test, seed=seed)
    for r in records:
        r.pop("_official", None)
    return records


def stratified_sample(rows, n, seed=0):
    if not n or len(rows) <= n:
        return rows
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(row_stratum(r), []).append(r)
    frac = n / len(rows)
    out, rema = [], []
    for k in sorted(by):
        rs = by[k][:]
        rng.shuffle(rs)
        exact = len(rs) * frac
        take = int(exact)
        out += rs[:take]
        rema.append((exact - take, k, rs[take:]))
    for _, _, rs in sorted(rema, key=lambda x: -x[0])[: n - len(out)]:
        out.append(rs[0])
    rng.shuffle(out)
    return out


def split_report(records, min_rows=30):
    import collections
    c = collections.Counter((r["split"],) + row_stratum(r) for r in records)
    keys = sorted({k[1:] for k in c})
    tot = {sp: sum(v for k, v in c.items() if k[0] == sp) for sp in ("train", "dev", "test")}
    lines = [f"{'dataset':<20}{'halluc':>7}{'length':>8}{'train':>9}{'dev':>7}{'test':>7}"]
    warnings = []
    for k in keys:
        tr, dv, te = (c.get((sp,) + k, 0) for sp in ("train", "dev", "test"))
        lines.append(f"{k[0]:<20}{k[1]:>7}{k[2]:>8}{tr:>9}{dv:>7}{te:>7}")
        for sp, v in (("dev", dv), ("test", te)):
            if 0 < v < min_rows:
                warnings.append(f"{sp}: {k} has only {v} rows - its metrics will be noisy")
    lines.append(f"{'TOTAL':<35}{tot['train']:>9}{tot['dev']:>7}{tot['test']:>7}")
    return "\n".join(lines), warnings


# ----------------------------------------------------------------- loaders (network)

RAGTRUTH_BASE = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"


def _download(url, path):
    """HTTPS download that works on python.org macOS installs (no root certificates): certifi bundle."""
    import shutil
    import ssl
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    tmp = path + ".part"
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_ragtruth(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    out = []
    for name in ("response.jsonl", "source_info.jsonl"):
        p = os.path.join(cache_dir, name)
        if not os.path.exists(p):
            print(f"  downloading RAGTruth {name} ...")
            try:
                _download(RAGTRUTH_BASE + name, p)
            except Exception as e:
                raise SystemExit(f"\nCould not download {RAGTRUTH_BASE + name}\n  ({e})\n"
                                 f"Download it manually, then re-run:\n  curl -L -o '{p}' {RAGTRUTH_BASE + name}")
        with open(p, encoding="utf-8") as f:
            out.append([json.loads(l) for l in f if l.strip()])
    return out[0], out[1]


def hf_rows(name, config=None, split="train", limit=None, seed=0):
    from datasets import load_dataset
    ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    if limit and len(ds) > limit:
        ds = ds.shuffle(seed=seed).select(range(limit))
    return ds
