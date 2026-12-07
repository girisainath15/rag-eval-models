"""Offline tests (no torch, no downloads):  python tests/test_offline.py"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from releval import data as rd  # noqa: E402
from releval.metrics import best_threshold, seq_metrics  # noqa: E402


def test_hard_negatives():
    qs = ["who wrote the hobbit novel", "who wrote the lord of the rings novel", "when did the hobbit film release",
          "capital city of france", "capital city of germany", "how tall is mount everest", "how tall is k2 mountain",
          "who painted the mona lisa", "who painted starry night", "boiling point of water",
          "freezing point of water", "speed of light in vacuum"]
    hard = rd.mine_hard_negatives(qs)
    assert hard
    stop = {"the", "of", "is", "who", "how", "when", "did"}
    for i, j in hard.items():
        assert i != j and set(qs[i].split()) & set(qs[j].split()) - stop


def test_pairs_concat_evasive():
    rng = random.Random(0)
    items = [(f"question about topic {i} city", f"answer {i}") for i in range(30)]
    recs = list(rd.pairs_with_negatives(items, "x", rng, "x"))
    assert sum(r["label"] for r in recs) == 30
    for r in recs:
        if r["label"] == 0:
            assert r["response"] != f"answer {r['query'].split()[3]}"
    pos = [rd.rel("q", "a" * 400, 1, "s", "train"), rd.rel("q", "b" * 400, 1, "s", "train")]
    out = rd.concat_same_query(pos, random.Random(1), rate=1.0)
    assert len(out) == 1 and out[0]["label"] == 1
    ev = rd.evasive_negatives(pos, 1.0, random.Random(2))
    assert len(ev) == 2 and all(r["label"] == 0 and r["response"] in rd.EVASIVE for r in ev)


def test_sources():
    wq = [{"question_id": "q1", "question": "who?", "answer": "A did.", "label": 1},
          {"question_id": "q1", "question": "who?", "answer": "Other.", "label": 0},
          {"question_id": "q2", "question": "what?", "answer": "No.", "label": 0}]
    assert sorted(r["label"] for r in rd.convert_wikiqa(wq, "train")) == [0, 1]
    ctx = "Paris is the capital of France. It has many museums and many famous cafes. The Seine flows through it."
    sq = [{"title": "Paris", "context": ctx, "question": "What is the capital of France?",
           "answers": {"text": ["Paris"], "answer_start": [0]}}]
    out = list(rd.convert_squad(sq, "train"))
    assert out[0]["label"] == 1 and out[1]["label"] == 0 and "Paris" not in out[1]["response"]
    mm = [{"query": "q1", "answers": ["a1"], "wellFormedAnswers": []},
          {"query": "q2", "answers": ["No Answer Present."], "wellFormedAnswers": []}]
    assert rd.marco_items(mm) == [("q1", "a1")]
    assert rd.nq_items([{"query": "q", "answer": "p"}, {"query": " ", "answer": "p"}]) == [("q", "p")]


def test_metrics():
    y, s = [1, 1, 1, 0, 0], [0.9, 0.8, 0.7, 0.2, 0.1]
    m = seq_metrics(y, s, best_threshold(y, s))
    assert m["f1"] == 1.0 and m["auc"] == 1.0





def _fake_records(seed=0):
    rng = random.Random(seed)
    recs = []
    for fam, n, length in (("nq", 2000, 900), ("msmarco", 2000, 80), ("wikiqa", 400, 150), ("squad", 800, 120)):
        for i in range(n):
            q = f"{fam} question number {i}"
            recs.append(rd.rel(q, "x" * (length + rng.randint(0, 2000 if fam == "nq" else 50)), 1, fam, "train"))
            if rng.random() < 0.8:
                recs.append(rd.rel(q, "y" * length, 0, f"{fam}/hard", "train"))
    recs += rd.evasive_negatives(recs, 0.1, rng)
    return recs


def test_stratified_group_split():
    recs = rd.stratified_group_split(_fake_records(), dev=0.05, test=0.05, seed=1)
    # 1) no question in two splits
    seen = {}
    for r in recs:
        g = rd.group_key(r["query"])
        assert seen.setdefault(g, r["split"]) == r["split"]
    # 2) every group stratum split ~90/5/5
    groups = {}
    for r in recs:
        groups.setdefault(rd.group_key(r["query"]), []).append(r)
    by = {}
    for rows in groups.values():
        by.setdefault(rd.group_stratum(rows), []).append(rows[0]["split"])
    for k, sps in by.items():
        if len(sps) >= 100:
            for sp, target in (("test", 0.05), ("dev", 0.05)):
                frac = sps.count(sp) / len(sps)
                assert abs(frac - target) < 0.012, (k, sp, frac)
    # 3) label ratio per split close to overall
    overall = sum(r["label"] for r in recs) / len(recs)
    for sp in ("train", "dev", "test"):
        rs = [r for r in recs if r["split"] == sp]
        assert abs(sum(r["label"] for r in rs) / len(rs) - overall) < 0.03
    table, warnings = rd.split_report(recs)
    assert "TOTAL" in table


def test_stratified_sample():
    recs = _fake_records(1)
    s = rd.stratified_sample(recs, 500, seed=0)
    assert len(s) == 500
    full = {}
    for r in recs:
        full[rd.row_stratum(r)] = full.get(rd.row_stratum(r), 0) + 1
    samp = {}
    for r in s:
        samp[rd.row_stratum(r)] = samp.get(rd.row_stratum(r), 0) + 1
    for k, v in full.items():
        assert abs(samp.get(k, 0) - v * 500 / len(recs)) <= 1.0, k


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
