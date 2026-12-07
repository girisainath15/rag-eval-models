"""Evaluate the exported ONNX model on retrieval data it never saw in training.

Built-in unseen sets (BEIR test splits, not used by build_data.py):
  fiqa     - financial StackExchange questions, answer posts as documents   (BeIR/fiqa + BeIR/fiqa-qrels)
  scifact  - scientific claims, paper abstracts as documents                (BeIR/scifact + BeIR/scifact-qrels)
  any other BEIR name with the same layout works too, e.g. --sets nfcorpus

Rows built per question, the way a real RAG retriever would see them:
  positive          a document judged relevant
  retrieved_hard    the top TF-IDF document that is NOT judged relevant (what your retriever would wrongly return)
  random            a random document
  set_with_gold     top-5 retrieved docs joined, with a relevant doc included    -> label 1
  set_without_gold  top-5 retrieved docs joined, no judged-relevant doc          -> label 0

    python scripts/eval_unseen.py --model export/ctx-ettin32
    python scripts/eval_unseen.py --model export/ctx-ettin32 --sets fiqa --n 300
    python scripts/eval_unseen.py --model export/ctx-ettin32 --sets none --jsonl my_golden.jsonl
      (my_golden.jsonl rows: {"query": ..., "context": ..., "label": 1|0, "kind": optional})

Caveat: BEIR judgments are not exhaustive, so some "retrieved_hard" docs are really relevant;
their catch rate reads pessimistic. Writes <out>/unseen_report.json + unseen_predictions.jsonl.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from ctxeval import data as cd  # noqa: E402
from ctxeval.metrics import best_threshold, seq_metrics  # noqa: E402

LEN_BUCKETS = [(0, 256, "<=256"), (257, 1024, "257-1024"), (1025, 4096, "1025-4096"), (4097, 10 ** 9, ">4096")]


def load_beir(name, n, seed):
    """Returns (queries {qid: text}, corpus {did: text}, relevant {qid: set(did)}) for n test queries."""
    from datasets import load_dataset
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    qrels = load_dataset(f"BeIR/{name}-qrels", split="test")
    qtext = {str(r["_id"]): r["text"] for r in queries}
    ctext = {str(r["_id"]): ((r.get("title") or "") + "\n" + r["text"]).strip() for r in corpus}
    rel = {}
    for r in qrels:
        if r["score"] > 0 and str(r["corpus-id"]) in ctext:
            rel.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
    qids = sorted(q for q in rel if q in qtext)
    random.Random(seed).shuffle(qids)
    return {q: qtext[q] for q in qids[:n]}, ctext, rel


def tfidf_topk(queries, corpus, k=10, batch=200):
    """Simple lexical retriever standing in for your RAG retriever: top-k doc ids per query."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    dids = list(corpus)
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=300000)
    D = vec.fit_transform([corpus[d] for d in dids])
    qids = list(queries)
    Q = vec.transform([queries[q] for q in qids])
    out = {}
    for s in range(0, len(qids), batch):
        sims = (Q[s:s + batch] @ D.T).toarray()
        top = np.argsort(-sims, axis=1)[:, :k]
        for i, row in enumerate(top):
            out[qids[s + i]] = [dids[j] for j in row]
    return out


def build_rows(name, queries, corpus, rel, rng, set_k=5):
    top = tfidf_topk(queries, corpus)
    all_dids = list(corpus)
    rows = []
    for qid, q in queries.items():
        gold = sorted(rel[qid])
        g = rng.choice(gold)
        rows.append({"query": q, "context": corpus[g], "label": 1, "set": name, "kind": "positive"})
        hard = next((d for d in top[qid] if d not in rel[qid]), None)
        if hard:
            rows.append({"query": q, "context": corpus[hard], "label": 0, "set": name, "kind": "retrieved_hard"})
        rnd = rng.choice(all_dids)
        if rnd not in rel[qid]:
            rows.append({"query": q, "context": corpus[rnd], "label": 0, "set": name, "kind": "random"})
        retrieved_neg = [d for d in top[qid] if d not in rel[qid]][:set_k]
        if len(retrieved_neg) >= 2:
            with_gold = retrieved_neg[:set_k - 1]
            with_gold.insert(rng.randrange(len(with_gold) + 1), g)
            rows.append({"query": q, "context": "\n\n".join(corpus[d] for d in with_gold), "label": 1,
                         "set": name, "kind": "set_with_gold"})
            rows.append({"query": q, "context": "\n\n".join(corpus[d] for d in retrieved_neg), "label": 0,
                         "set": name, "kind": "set_without_gold"})
    return rows


def load_golden(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows.append({"query": r["query"], "context": r["context"], "label": int(r["label"]),
                         "set": os.path.basename(path),
                         "kind": r.get("kind") or ("positive" if int(r["label"]) == 1 else "negative")})
    return rows


def drop_seen(rows, train_path):
    if not os.path.exists(train_path):
        print(f"  (no {train_path} found - skipping overlap check)")
        return rows, 0
    seen = set()
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                seen.add(cd.group_key(json.loads(line)["query"]))
    keep = [r for r in rows if cd.group_key(r["query"]) not in seen]
    return keep, len(rows) - len(keep)


def summarize(rows, thr):
    y = np.array([r["label"] for r in rows])
    s = np.array([r["score"] for r in rows])
    out = {"n": len(rows), "at_deployed_threshold": seq_metrics(y, s, thr), "accept_rate": {}, "catch_rate": {}}
    for kind in sorted({r["kind"] for r in rows}):
        m = np.array([r["kind"] == kind for r in rows])
        lab = rows[int(np.argmax(m))]["label"]
        if lab == 1:
            out["accept_rate"][kind] = float((s[m] >= thr).mean())
        else:
            out["catch_rate"][kind] = float((s[m] < thr).mean())
    if len(set(y.tolist())) == 2:
        t_best = best_threshold(y, s)
        out["oracle_threshold"] = {"threshold": t_best, **{k: v for k, v in seq_metrics(y, s, t_best).items()
                                                           if k in ("f1", "precision", "recall", "accuracy")}}
    out["by_length"] = {}
    toks = np.array([r["tokens"] for r in rows])
    for lo, hi, name in LEN_BUCKETS:
        m = (toks >= lo) & (toks <= hi)
        if m.sum() >= 20:
            sub = seq_metrics(y[m], s[m], thr)
            out["by_length"][name] = {"n": int(m.sum()), "auc": sub["auc"], "accuracy": sub["accuracy"]}
    return out


def print_summary(name, r):
    a = r["at_deployed_threshold"]
    print(f"\n== {name}  (n={r['n']})")
    print(f"  AUC {a['auc']:.3f} | at deployed threshold: accuracy {a['accuracy']:.3f}  "
          f"F1 {a['f1']:.3f}  precision {a['precision']:.3f}  recall {a['recall']:.3f}")
    for k, v in r["accept_rate"].items():
        print(f"  {k:<18} accepted: {v:.1%}")
    for k, v in r["catch_rate"].items():
        print(f"  {k:<18} caught:   {v:.1%}")
    if "oracle_threshold" in r:
        o = r["oracle_threshold"]
        print(f"  best threshold for THIS set would be {o['threshold']:.3f} -> F1 {o['f1']:.3f} (reference only)")
    for b, v in r["by_length"].items():
        print(f"  length {b:<10} n={v['n']:<5} AUC {v['auc']:.3f}  accuracy {v['accuracy']:.3f}")


def print_errors(rows, thr, k=4):
    cut = lambda t: (t[:110].replace("\n", " ") + "...") if len(t) > 110 else t.replace("\n", " ")  # noqa: E731
    fr = sorted([r for r in rows if r["label"] == 1 and r["score"] < thr], key=lambda r: r["score"])[:k]
    fa = sorted([r for r in rows if r["label"] == 0 and r["score"] >= thr], key=lambda r: -r["score"])[:k]
    if fr:
        print("  worst false rejects (relevant context, scored low):")
        for r in fr:
            print(f"    {r['score']:.3f} [{r['kind']}] Q: {cut(r['query'])}\n           C: {cut(r['context'])}")
    if fa:
        print("  worst false accepts (irrelevant context, scored high):")
        for r in fa:
            print(f"    {r['score']:.3f} [{r['kind']}] Q: {cut(r['query'])}\n           C: {cut(r['context'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="export folder (model.int8.onnx, tokenizer, ctx_config.json)")
    ap.add_argument("--sets", nargs="+", default=["fiqa", "scifact"], help="BEIR names, or 'none'")
    ap.add_argument("--jsonl", action="append", default=[], help="your own labelled JSONL (repeatable)")
    ap.add_argument("--n", type=int, default=500, help="test questions per BEIR set")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from ctxeval.infer import ContextScorer
    cs = ContextScorer(args.model, quantized=not args.fp32)
    thr = args.threshold if args.threshold is not None else cs.thr
    rng = random.Random(args.seed)
    out_dir = args.out or args.model
    print(f"model {args.model} ({'fp32' if args.fp32 else 'int8'}) | threshold {thr:.3f} | window {cs.max_len}")

    rows = []
    for s in [x for x in args.sets if x != "none"]:
        print(f"loading BEIR/{s} + retrieving top-10 per question ...")
        q, c, rel = load_beir(s, args.n, args.seed)
        rows += build_rows(s, q, c, rel, rng)
    for path in args.jsonl:
        rows += load_golden(path)
    if not rows:
        sys.exit("nothing to evaluate: pass --sets and/or --jsonl")
    rows, dropped = drop_seen(rows, args.train)
    print(f"{len(rows)} pairs to score ({dropped} dropped: question also in training data)")

    t0 = time.time()
    scores = cs.score_batch([(r["query"], r["context"]) for r in rows])
    el = time.time() - t0
    for r, sc in zip(rows, scores):
        r["score"] = sc["context_relevance"]
        r["tokens"] = len(cs.tok(r["query"], r["context"], truncation=False)["input_ids"])
    print(f"scored in {el:.1f}s ({1000 * el / len(rows):.1f} ms/pair, batched)")

    report = {"model": args.model, "threshold": thr, "dropped_seen": dropped, "sets": {}}
    for name in sorted({r["set"] for r in rows}):
        sub = [r for r in rows if r["set"] == name]
        report["sets"][name] = summarize(sub, thr)
        print_summary(name, report["sets"][name])
        print_errors(sub, thr)
    report["overall"] = summarize(rows, thr)
    print_summary("OVERALL", report["overall"])
    with open(os.path.join(out_dir, "unseen_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, "unseen_predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_dir}/unseen_report.json and unseen_predictions.jsonl")


if __name__ == "__main__":
    main()
