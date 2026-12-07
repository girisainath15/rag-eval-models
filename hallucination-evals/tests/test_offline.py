"""Offline tests (no torch, no downloads):  python tests/test_offline.py"""
import importlib.util
import os
import random
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from halleval import data as hd  # noqa: E402
from halleval.evaluation import evaluate_feats  # noqa: E402
from halleval.light import IGNORE, char_prf, merge_spans, token_labels, token_soft  # noqa: E402


def test_token_targets():
    # [CLS] ctx [SEP] "Acme" " was" " founded" " in" " 2004" [SEP]
    sids = [None, 0, None, 1, 1, 1, 1, 1, None]
    offs = [(0, 0), (0, 3), (0, 0), (0, 4), (4, 8), (8, 16), (16, 19), (19, 24), (0, 0)]
    assert token_labels(sids, offs, [[20, 24]]) == [IGNORE] * 3 + [0, 0, 0, 0, 1, IGNORE]
    assert token_labels(sids, offs, None) == [IGNORE] * 9
    soft = token_soft(sids, offs, [[20, 24, 0.8]])
    assert soft[7] == 0.8 and soft[3] == 0.0 and soft[0] == -1.0
    assert token_soft(sids, offs, None) == [-1.0] * 9


def test_merge_and_char_f1():
    text = "Acme was founded in 2004 by Mark Chen."
    offs = [(0, 4), (5, 8), (9, 16), (17, 19), (20, 24), (25, 27), (28, 32), (33, 37), (37, 38)]
    probs = [.1, .1, .1, .2, .9, .3, .8, .85, .2]
    spans = merge_spans(text, offs, probs, 0.5)
    assert [s["text"] for s in spans] == ["2004", "Mark Chen"]
    assert char_prf([spans], [[[20, 24], [28, 37]]])["f1"] == 1.0
    m = char_prf([spans], [[[20, 24]]])
    assert m["recall"] == 1.0 and m["precision"] < 1.0


def test_ragtruth_and_split():
    sources = [{"source_id": f"s{i}", "task_type": "QA", "prompt": f"Context {i}: Acme was founded in 1998."}
               for i in range(200)]
    responses = []
    for i in range(200):
        for j in range(6):
            responses.append({"id": f"{i}-{j}", "source_id": f"s{i}", "quality": "good",
                              "split": "test" if i < 20 else "train",
                              "response": "Acme was founded in 2001." if j % 2 else "Acme was founded in 1998.",
                              "labels": [{"start": 20, "end": 24, "text": "2001"}] if j % 2 else []})
    rows = list(hd.convert_ragtruth(responses, sources, 5000))
    assert rows[1]["spans"] == [[20, 24]] and rows[1]["label"] == 1 and rows[0]["spans"] == []
    he = list(hd.convert_halueval("qa", [{"knowledge": "k", "question": "q", "right_answer": "a",
                                          "hallucinated_answer": "b"}] * 50, 5000))
    assert he[0]["spans"] == [] and he[1]["spans"] is None
    hd.assign_splits(rows + he, seed=1)
    for r in rows:  # official RAGTruth test stays test, official train never becomes test
        assert (r["split"] == "test") == (int(r["_doc"][1:]) < 20)
    doc_split = {}
    for r in rows:
        assert doc_split.setdefault(r["_doc"], r["split"]) == r["split"]
    assert any(r["split"] == "dev" for r in rows)
    pert = hd.add_perturbations(rows, 1.0, random.Random(0))
    assert pert and all(p["spans"] and p["label"] == 1 for p in pert)
    for p in pert:
        s, e = p["spans"][0]
        assert p["response"][s:e] != ""


def test_evaluate_direction():
    feats = []
    for i in range(40):
        bad = i % 2 == 0
        feats.append({"resp_idx": [0, 1], "hard": [0, 1] if bad else [0, 0], "gold": [[5, 9]] if bad else [],
                      "label": int(bad), "response": "abcd efgh", "resp_offsets": [(0, 4), (5, 9)]})
    probs = [np.array([0.1, 0.9]) if f["label"] else np.array([0.1, 0.2]) for f in feats]
    rep = evaluate_feats(feats, probs, 0.5)
    assert rep["token"]["f1"] == 1.0 and rep["char_span"]["f1"] == 1.0
    assert rep["response"]["auc"] == 1.0 and rep["response"]["f1"] == 1.0  # high score = hallucinated


def test_detect_min_over_windows():
    from halleval.infer import HallucinationScorer
    hs = HallucinationScorer.__new__(HallucinationScorer)
    hs.thr = 0.5
    hs._windows = lambda q, c, r: ["w1", "w2"]
    hs._encode = lambda a, b: a
    offs = [(0, 4), (5, 9), (10, 14)]
    table = {"w1": (np.array([0.9, 0.2, 0.8]), offs), "w2": (np.array([0.1, 0.3, 0.9]), offs)}
    hs._token_probs = lambda encs: [table[e.split("\n")[-1].strip()] for e in encs]
    out = hs.detect("ctx", "Acme Corp 2004")
    # token 1 is supported by window 2 -> not flagged; token 3 unsupported by both -> flagged
    assert [s["text"] for s in out["spans"]] == ["2004"] and out["windows"] == 2
    assert abs(out["hallucination_score"] - 0.8) < 1e-6


def test_unseen_summary_direction():
    spec = importlib.util.spec_from_file_location("eu", os.path.join(ROOT, "scripts", "eval_unseen.py"))
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    rows = [{"label": l, "score": 0.9 if l else 0.1, "sub": "DROP", "spans": None} for l in (0, 1) for _ in range(30)]
    rep = eu.summarize(rows, 0.5)
    assert rep["response"]["auc"] == 1.0 and rep["hallucinated_caught"] == 1.0 and rep["clean_accepted"] == 1.0


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and isinstance(f, types.FunctionType):
            f()
            print("ok", n)
