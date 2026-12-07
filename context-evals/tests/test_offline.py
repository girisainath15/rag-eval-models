"""Offline tests (no torch, no downloads):  python tests/test_offline.py"""
import importlib.util
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ctxeval import data as cd  # noqa: E402
from ctxeval.metrics import best_threshold, seq_metrics  # noqa: E402


def test_msmarco():
    rows = [{"query": "q1", "passages": {"is_selected": [0, 1, 0], "passage_text": ["a", "b", "c"]}},
            {"query": "q2", "passages": {"is_selected": [0, 0], "passage_text": ["d", "e"]}}]
    out = list(cd.convert_msmarco(rows, random.Random(0)))
    assert out[0] == cd.rec("q1", "b", 1, "msmarco")
    assert out[1]["label"] == 0 and out[1]["context"] in {"a", "c"}
    assert len(out) == 2  # q2 has no selected passage -> skipped


def test_squad():
    p1 = "Paris is the capital of France. It is known for museums."
    p2 = "The Seine river flows through northern France and many towns."
    rows = [{"title": "France", "context": p1, "question": "What is the capital of France?",
             "answers": {"text": ["Paris"], "answer_start": [0]}},
            {"title": "France", "context": p2, "question": "How long is the Seine?",
             "answers": {"text": [], "answer_start": []}}]
    out = list(cd.convert_squad(rows, random.Random(1)))
    kinds = {(r["source"], r["label"]) for r in out}
    assert ("squad", 1) in kinds and ("squad/unanswerable", 0) in kinds
    for r in out:
        if r["source"] == "squad/same-article":
            assert r["context"] == p2 and r["label"] == 0


def test_nq():
    rows = [{"query": f"capital city of country {i}", "answer": f"passage {i}"} for i in range(30)]
    out = list(cd.convert_nq(rows, random.Random(0)))
    assert sum(r["label"] for r in out) == 30


def test_composites():
    rng = random.Random(0)
    recs = [cd.rec(f"question {i}", f"gold passage {i} " * 20, 1, "nq") for i in range(30)]
    recs += [cd.rec("question 0", "hard negative for question 0 " * 10, 0, "nq/hard")]
    out = cd.make_composites(recs, rng, target_chars=2000, rate=1.0, tag="medium")
    pos = [r for r in out if r["label"] == 1]
    neg = [r for r in out if r["label"] == 0]
    assert len(pos) == len(neg) == 30
    for p, n in zip(pos, neg):
        gold = f"gold passage {p['query'].split()[1]} "
        assert gold in p["context"] and len(p["context"]) >= 2000
        assert gold * 20 not in n["context"]
    assert "hard negative for question 0" in neg[0]["context"]


def test_split_and_sample():
    rng = random.Random(0)
    recs = []
    for fam, n, L in (("msmarco", 1500, 300), ("squad", 1500, 700), ("nq", 1500, 900)):
        for i in range(n):
            q = f"{fam} q {i}"
            recs.append(cd.rec(q, "x" * (L + rng.randint(0, 3000)), 1, fam))
            recs.append(cd.rec(q, "y" * L, 0, f"{fam}/hard"))
    cd.stratified_group_split(recs, seed=1)
    seen = {}
    for r in recs:
        assert seen.setdefault(cd.group_key(r["query"]), r["split"]) == r["split"]
    te = sum(r["split"] == "test" for r in recs) / len(recs)
    assert abs(te - 0.05) < 0.01
    s = cd.stratified_sample(recs, 300)
    assert len(s) == 300
    table, _ = cd.split_report(recs)
    assert "TOTAL" in table


def test_unseen_build():
    spec = importlib.util.spec_from_file_location("eu", os.path.join(ROOT, "scripts", "eval_unseen.py"))
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    topics = ["tax", "loan", "stock", "bond", "pension", "credit", "mortgage", "dividend"]
    corpus = {f"d{i}": f"document about {t} number {i} with {t} details" for i, t in enumerate(topics * 5)}
    queries = {f"q{j}": f"question about {t}" for j, t in enumerate(topics)}
    rel = {f"q{j}": {f"d{j}"} for j in range(len(topics))}
    rows = eu.build_rows("fake", queries, corpus, rel, random.Random(0))
    kinds = {r["kind"] for r in rows}
    assert {"positive", "retrieved_hard", "set_with_gold", "set_without_gold"} <= kinds
    for r in rows:
        if r["kind"] == "set_without_gold":
            assert corpus[f"d{list(queries.values()).index(r['query'])}"] not in r["context"].split("\n\n")
    for r in rows:
        r["score"] = 0.8 if r["label"] else 0.2
        r["tokens"] = 100
    rep = eu.summarize(rows, 0.5)
    assert rep["at_deployed_threshold"]["f1"] == 1.0


def test_metrics():
    y, s = [1, 1, 1, 0, 0], [0.9, 0.8, 0.7, 0.2, 0.1]
    m = seq_metrics(y, s, best_threshold(y, s))
    assert m["f1"] == 1.0 and m["auc"] == 1.0


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
