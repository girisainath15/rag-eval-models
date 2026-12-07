"""Context-relevance data.

Label definition: a context is RELEVANT (1) if it contains information that answers, or
directly helps answer, the question. A passage that is on-topic but does not contain the
answer is NOT relevant (0). That is the distinction a RAG retriever actually gets wrong.

Record: {"query", "context", "label" (1/0), "source", "split"}
Converters are pure functions (unit-tested offline); hf_rows() does the downloading.
"""
import hashlib
import random
import re


def split_of(key, dev=0.05, test=0.05):
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "dev" if h < test + dev else "train"


def rec(query, context, label, source, split="train"):
    return {"query": query, "context": context, "label": int(label), "source": source, "split": split}


def hf_rows(name, config=None, split="train", limit=None, seed=0):
    from datasets import load_dataset
    ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    if limit and len(ds) > limit:
        ds = ds.shuffle(seed=seed).select(range(limit))
    return ds


# ----------------------------------------------------------------- hard negatives

def mine_hard_negatives(queries, max_sim=0.8, min_sim=0.15, k=6):
    """Index of the most similar *different* query (TF-IDF cosine), or nothing.
    Above max_sim = probably a paraphrase (false negative); below min_sim = not hard."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    X = TfidfVectorizer(min_df=2, stop_words="english", sublinear_tf=True).fit_transform(queries)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(queries)), metric="cosine").fit(X)
    dist, idx = nn.kneighbors(X)
    out = {}
    for i in range(len(queries)):
        for d, j in zip(dist[i], idx[i]):
            if j != i and min_sim <= (1 - d) < max_sim and queries[j].strip().lower() != queries[i].strip().lower():
                out[i] = int(j)
                break
    return out


# ----------------------------------------------------------------- sources

def convert_msmarco(rows, rng):
    """MS MARCO v1.1: each query has ~10 Bing passages; is_selected=1 marks the one(s) a human
    used to answer. Selected -> 1; an unselected passage from the same results list -> 0.
    (Unselected is noisy: MS MARCO labels are not exhaustive. Teacher distillation softens it.)"""
    for r in rows:
        p = r.get("passages") or {}
        texts, sel = p.get("passage_text") or [], p.get("is_selected") or []
        pos = [t for t, s in zip(texts, sel) if s == 1 and t.strip()]
        neg = [t for t, s in zip(texts, sel) if s != 1 and t.strip()]
        if not pos:
            continue  # no human-selected passage: no clean positive
        yield rec(r["query"], pos[0], 1, "msmarco")
        if neg:
            yield rec(r["query"], rng.choice(neg), 0, "msmarco/unselected")


def convert_squad(rows, rng):
    """SQuAD v2. Answerable: question + its paragraph -> 1, and another paragraph of the SAME
    article -> 0 (same topic, no answer). Unanswerable: question + its paragraph -> 0
    (written to look answerable from that paragraph: the hardest negatives available)."""
    rows = list(rows)
    by_title = {}
    for r in rows:
        ps = by_title.setdefault(r["title"], [])
        if r["context"] not in ps:
            ps.append(r["context"])
    for r in rows:
        if r["answers"]["text"]:
            yield rec(r["question"], r["context"], 1, "squad")
            others = [c for c in by_title[r["title"]] if c != r["context"]
                      and r["answers"]["text"][0].lower() not in c.lower()]
            if others and rng.random() < 0.5:
                yield rec(r["question"], rng.choice(others), 0, "squad/same-article")
        else:
            yield rec(r["question"], r["context"], 0, "squad/unanswerable")


def convert_nq(rows, rng):
    """Natural Questions passages: the Wikipedia passage that answers the query -> 1; the passage
    answering the most similar OTHER query -> 0 (hard); a random passage -> 0 (easy, half the time)."""
    items = [(r["query"], r["answer"]) for r in rows if r["query"].strip() and r["answer"].strip()]
    hard = mine_hard_negatives([q for q, _ in items]) if len(items) > 10 else {}
    for i, (q, a) in enumerate(items):
        yield rec(q, a, 1, "nq")
        if i in hard and items[hard[i]][1] != a:
            yield rec(q, items[hard[i]][1], 0, "nq/hard")
        if rng.random() < 0.5:
            j = rng.randrange(len(items))
            if items[j][1] != a:
                yield rec(q, items[j][1], 0, "nq/random")


# ----------------------------------------------------------------- multi-chunk contexts

def make_composites(records, rng, target_chars, rate, tag, pool=None):
    """RAG contexts are several chunks joined together. For a sample of positive rows build:
      label 1: the gold passage at a random position among distractor passages
      label 0: the same kind of chunk set WITHOUT the gold passage (uses the query's own hard
               negative when it has one, so the set stays on-topic)
    Distractors come from other queries' passages. Lengths are controlled by target_chars."""
    pool = pool or [r["context"] for r in records]
    hard_for, pos_for = {}, {}
    for r in records:
        if r["label"] == 1:
            pos_for.setdefault(r["query"], set()).add(r["context"])
        elif "/random" not in r["source"]:
            hard_for.setdefault(r["query"], []).append(r["context"])

    def draw(exclude):
        for _ in range(100):  # never a passage that is a positive for this question
            d = rng.choice(pool)
            if d not in exclude:
                return d
        return None

    out = []
    for r in records:
        if r["label"] != 1 or rng.random() > rate:
            continue
        gold, distract, total = r["context"], [], len(r["context"])
        banned = set(pos_for.get(r["query"], ())) | {gold}
        while total < target_chars and len(distract) < 60:
            d = draw(banned | set(distract))
            if d is None:
                break
            distract.append(d)
            total += len(d) + 2
        k = rng.randrange(len(distract) + 1)
        out.append(rec(r["query"], "\n\n".join(distract[:k] + [gold] + distract[k:]), 1,
                       f"composite-{tag}", r["split"]))
        neg = list(distract)
        filler = rng.choice(hard_for[r["query"]]) if r["query"] in hard_for else draw(banned | set(distract))
        if filler is not None:
            neg.insert(rng.randrange(len(neg) + 1), filler)
        out.append(rec(r["query"], "\n\n".join(neg), 0, f"composite-{tag}", r["split"]))
    return out


# ----------------------------------------------------------------- stratified, grouped split

AUX_SOURCES = {"composite-medium", "composite-long"}


def family(source):
    return (source or "?").split("/")[0]


def length_bucket(chars):
    return "short" if chars < 600 else "medium" if chars < 4000 else "long"


def group_key(query):
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", (query or "").lower())).strip()


def row_stratum(r):
    return (family(r.get("source")), int(r["label"]), length_bucket(len(r["context"])))


def group_stratum(rows):
    fams = [family(r.get("source")) for r in rows if family(r.get("source")) not in AUX_SOURCES]
    fam = max(set(fams), key=fams.count) if fams else family(rows[0].get("source"))
    labels = {int(r["label"]) for r in rows}
    comp = "pos+neg" if labels == {0, 1} else "pos" if labels == {1} else "neg"
    return (fam, comp, length_bucket(max(len(r["context"]) for r in rows)))


def stratified_group_split(records, dev=0.05, test=0.05, seed=13):
    """Split per GROUP (normalised question), stratified by (dataset, label mix, context length).
    Every stratum is cut at exactly dev/test proportions; no question spans two splits."""
    groups = {}
    for r in records:
        groups.setdefault(group_key(r["query"]), []).append(r)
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
