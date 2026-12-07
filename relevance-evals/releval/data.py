"""Faithfulness data.

Label definition: FAITHFUL (1) = every claim in the response is supported by the context.
UNFAITHFUL (0) = at least one claim is contradicted by, or simply absent from, the context.
Faithfulness is not truth: a correct fact the context doesn't state is unfaithful.

Record: {"query" (may be ""), "context", "response", "label", "source", "split"}
Converters are pure functions (unit-tested offline); loaders at the bottom download.
"""
import hashlib
import json
import os
import random
import re
import urllib.request


def rec(query, context, response, label, source, split="train"):
    return {"query": query or "", "context": context, "response": response, "label": int(label),
            "source": source, "split": split}


from .common_light import sentences_with_offsets  # noqa: E402


# ----------------------------------------------------------------- sources

def convert_ragtruth(responses, sources, max_chars, sentence_rate, rng):
    """RAGTruth: real LLM outputs on QA / summary / data-to-text with human hallucination spans.
    Response-level row: label 1 if no span. Sentence-level rows (sampled): a response sentence
    is 0 if it overlaps a span, else 1. Sentence rows teach the model to judge single claims,
    which the inference code uses for long contexts and for the per-sentence breakdown."""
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
        spans = []
        for lab in r.get("labels") or []:
            st, en, txt = int(lab.get("start", 0)), int(lab.get("end", 0)), lab.get("text") or ""
            if txt and resp[st:en] != txt:
                k = resp.find(txt)
                if k < 0:
                    continue
                st, en = k, k + len(txt)
            if en > st:
                spans.append((st, en))
        fam = f"ragtruth/{s.get('task_type', 'NA')}"
        yield rec("", ctx, resp, int(not spans), fam)
        for st, en, sent in sentences_with_offsets(resp):
            if len(sent) > 25 and rng.random() < sentence_rate:
                bad = any(st < se and en > ss for ss, se in spans)
                yield rec("", ctx, sent.strip(), int(not bad), "ragtruth/sentence")


def convert_halueval(config, rows, max_chars):
    """HaluEval: paired right vs. hallucinated outputs for the same knowledge."""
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
        yield rec(q, ctx, pos, 1, f"halueval/{config}")
        yield rec(q, ctx, neg, 0, f"halueval/{config}")


def convert_anli(rows):
    """ANLI: adversarial NLI. entailment -> supported (1); neutral or contradiction -> 0."""
    for r in rows:
        if r["label"] in (0, 1, 2):
            yield rec("", r["premise"], r["hypothesis"], int(r["label"] == 0), "anli")


def add_perturbations(records, rate, rng):
    """For a sample of faithful rows, change one number / entity / add a negation -> unfaithful."""
    from .perturb import perturb
    out = []
    for r in records:
        if r["label"] != 1 or rng.random() > rate:
            continue
        res = perturb(r["response"], r["context"], rng)
        if res is not None:
            out.append(rec(r["query"], r["context"], res[0], 0, f"perturb/{res[2]}", r["split"]))
    return out


# ----------------------------------------------------------------- stratified, grouped split

AUX_SOURCES = {"perturb", "ragtruth/sentence"}


def family(source):
    s = source or "?"
    return "ragtruth/sentence" if s == "ragtruth/sentence" else s.split("/")[0]


def length_bucket(chars):
    return "short" if chars < 800 else "medium" if chars < 3000 else "long"


def group_key(r):
    """All responses about the same context share a group (RAGTruth has 6 per source document,
    HaluEval pairs share knowledge) so the same document never lands in two splits."""
    norm = re.sub(r"\s+", " ", (r["context"] or "").lower()).strip()[:2000]
    return hashlib.md5((norm + "|" + (r.get("query") or "").lower()).encode("utf-8")).hexdigest()


def row_stratum(r):
    return (family(r.get("source")), int(r["label"]), length_bucket(len(r["context"]) + len(r["response"])))


def group_stratum(rows):
    fams = [family(r.get("source")) for r in rows if family(r.get("source")) not in AUX_SOURCES]
    fam = max(set(fams), key=fams.count) if fams else family(rows[0].get("source"))
    labels = {int(r["label"]) for r in rows}
    comp = "pos+neg" if labels == {0, 1} else "pos" if labels == {1} else "neg"
    return (fam, comp, length_bucket(max(len(r["context"]) + len(r["response"]) for r in rows)))


def stratified_group_split(records, dev=0.05, test=0.05, seed=13):
    """Split per GROUP (same context), stratified by (dataset, label mix, length): exact dev/test
    proportions inside every stratum, and no context ever spans two splits."""
    groups = {}
    for r in records:
        groups.setdefault(group_key(r), []).append(r)
    strata = {}
    for g, rows in groups.items():
        strata.setdefault(group_stratum(rows), []).append(g)
    rng = random.Random(seed)
    for key in sorted(strata):
        gs = sorted(strata[key])
        rng.shuffle(gs)
        n = len(gs)
        n_test, n_dev = int(round(n * test)), int(round(n * dev))
        if n >= 3:
            n_test, n_dev = max(1, n_test), max(1, n_dev)
        for i, g in enumerate(gs):
            sp = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
            for r in groups[g]:
                r["split"] = sp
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
    lines = [f"{'dataset':<20}{'label':>6}{'length':>8}{'train':>9}{'dev':>7}{'test':>7}{'test %':>8}"]
    warnings = []
    for k in keys:
        tr, dv, te = (c.get((sp,) + k, 0) for sp in ("train", "dev", "test"))
        pct = 100 * te / max(1, tr + dv + te)
        lines.append(f"{k[0]:<20}{k[1]:>6}{k[2]:>8}{tr:>9}{dv:>7}{te:>7}{pct:>7.1f}%")
        for sp, v in (("dev", dv), ("test", te)):
            if v < min_rows:
                warnings.append(f"{sp}: {k} has only {v} rows - its metrics will be noisy")
    lines.append(f"{'TOTAL':<34}{tot['train']:>9}{tot['dev']:>7}{tot['test']:>7}")
    return "\n".join(lines), warnings


# ----------------------------------------------------------------- loaders (network)

RAGTRUTH_BASE = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"


def _download(url, path):
    """HTTPS download that works on python.org macOS installs (which ship without root
    certificates): uses certifi's CA bundle, installed alongside requests/datasets."""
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
        if os.path.exists(tmp):  # never leave a half-written file that a re-run would trust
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
                raise SystemExit(
                    f"\nCould not download {RAGTRUTH_BASE + name}\n  ({e})\n"
                    f"Download it manually, then re-run:\n"
                    f"  curl -L -o '{p}' {RAGTRUTH_BASE + name}")
        with open(p, encoding="utf-8") as f:
            out.append([json.loads(l) for l in f if l.strip()])
    return out[0], out[1]


def hf_rows(name, config=None, split="train", limit=None, seed=0):
    from datasets import load_dataset
    ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    if limit and len(ds) > limit:
        ds = ds.shuffle(seed=seed).select(range(limit))
    return ds