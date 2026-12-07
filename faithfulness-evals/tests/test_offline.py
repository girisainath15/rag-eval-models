"""Offline tests (no torch, no downloads):  python tests/test_offline.py"""
import importlib.util
import os
import random
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from faitheval import data as fd  # noqa: E402
from faitheval.common_light import premise  # noqa: E402
from faitheval.metrics import best_threshold, seq_metrics  # noqa: E402


def test_premise():
    assert premise("Q?", "ctx") == "Question: Q?\nctx" and premise("", "ctx") == "ctx"


def test_ragtruth_rows_and_sentences():
    sources = [{"source_id": "s1", "task_type": "QA", "prompt": "Context: Acme was founded in 1998 by Jane Ortiz."}]
    responses = [{"id": "1", "source_id": "s1", "split": "train", "quality": "good",
                  "response": "Acme was founded in 1998 by Jane Ortiz. It is based in Paris, France today.",
                  "labels": [{"start": 49, "end": 70, "text": "based in Paris, France"}]}]
    out = list(fd.convert_ragtruth(responses, sources, 5000, 1.0, random.Random(0)))
    whole = [r for r in out if r["source"] == "ragtruth/QA"]
    sents = [r for r in out if r["source"] == "ragtruth/sentence"]
    assert whole[0]["label"] == 0
    assert [s["label"] for s in sents] == [1, 0]  # first sentence supported, second not


def test_halueval_anli_perturb():
    he = list(fd.convert_halueval("qa", [{"knowledge": "k", "question": "q", "right_answer": "a",
                                          "hallucinated_answer": "b"}], 5000))
    assert [r["label"] for r in he] == [1, 0]
    an = list(fd.convert_anli([{"premise": "p", "hypothesis": "h", "label": 0},
                               {"premise": "p", "hypothesis": "h", "label": 1}]))
    assert [r["label"] for r in an] == [1, 0]
    recs = [fd.rec("", "Acme was founded in 1998.", "It was founded in 1998.", 1, "x")]
    pert = fd.add_perturbations(recs, 1.0, random.Random(0))
    assert pert and pert[0]["label"] == 0 and pert[0]["response"] != recs[0]["response"]


def test_group_split_keeps_documents_together():
    rng = random.Random(0)
    recs = []
    for i in range(1200):
        ctx = f"document {i} " + "x" * rng.choice([300, 1500, 4000])
        for j in range(6):  # RAGTruth-style: several responses per document
            recs.append(fd.rec("", ctx, f"response {j}", int(rng.random() < 0.6), "ragtruth/QA"))
    fd.stratified_group_split(recs, seed=1)
    seen = {}
    for r in recs:
        assert seen.setdefault(fd.group_key(r), r["split"]) == r["split"]
    te = sum(r["split"] == "test" for r in recs) / len(recs)
    assert abs(te - 0.05) < 0.012, te
    assert len(fd.stratified_sample(recs, 500)) == 500


def test_sentence_aggregation():
    from faitheval.infer import FaithfulnessScorer
    fs = FaithfulnessScorer.__new__(FaithfulnessScorer)
    fs.thr = 0.5
    fs._context_windows = lambda q, c, r: ["window A", "window B"]
    # sentence 1 supported only by window B, sentence 2 by neither
    table = {("window A", "Acme was founded in 1998 by Jane."): 0.1,
             ("window B", "Acme was founded in 1998 by Jane."): 0.9,
             ("window A", "It has offices on the Moon today."): 0.2,
             ("window B", "It has offices on the Moon today."): 0.3}
    fs._probs = lambda pairs: np.array([table[(a, b)] for a, b in pairs], dtype=np.float32)
    out = fs.score("ctx", "Acme was founded in 1998 by Jane. It has offices on the Moon today.")
    assert out["mode"] == "sentences" and out["windows"] == 2
    assert [s["supported"] for s in out["sentences"]] == [True, False]
    assert abs(out["faithfulness"] - 0.3) < 1e-6 and out["is_faithful"] is False


def test_unseen_summary():
    spec = importlib.util.spec_from_file_location("eu", os.path.join(ROOT, "scripts", "eval_unseen.py"))
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    rows = [{"sub": s, "label": l, "score": (0.8 if l else 0.2), "tokens": 300, "response": "r"}
            for s in ("FinanceBench", "DROP") for l in (0, 1) for _ in range(30)]
    samp = eu.per_source_sample(rows, 20, 0)
    assert len(samp) == 40
    rep = eu.summarize(rows, 0.5)
    assert rep["balanced_accuracy"] == 1.0 and set(rep["by_source"]) == {"FinanceBench", "DROP"}
    assert eu._norm("RAGTruth") == "ragtruth" and any(s in eu._norm("halueval_qa") for s in eu.SEEN)


def test_metrics():
    y, s = [1, 1, 1, 0, 0], [0.9, 0.8, 0.7, 0.2, 0.1]
    m = seq_metrics(y, s, best_threshold(y, s))
    assert m["f1"] == 1.0 and m["auc"] == 1.0


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and isinstance(f, types.FunctionType):
            f()
            print("ok", n)
