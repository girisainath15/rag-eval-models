"""Evaluate the exported ONNX model on data it never saw in training.

Built-in unseen sets (none of them are in build_data.py):
  gooaq  - Google "people also ask" questions, short answers        (sentence-transformers/gooaq)
  eli5   - Reddit "explain like I'm five", long-form answers         (sentence-transformers/eli5)
  fiqa   - financial StackExchange questions + answers, domain shift (BeIR/fiqa + BeIR/fiqa-qrels, test)
Negatives are built the same way for every set: an answer to a SIMILAR question (hard),
a random answer (easy), and evasive replies whose wording never appeared in training.

    python scripts/eval_unseen.py --model export/rel-ettin32-v2
    python scripts/eval_unseen.py --model export/rel-ettin32-v2 --sets fiqa eli5 --n 500
    python scripts/eval_unseen.py --model export/rel-ettin32-v2 --sets none --jsonl my_golden.jsonl
      (my_golden.jsonl rows: {"query": ..., "response": ..., "label": 1|0, "kind": optional})

Writes <out>/unseen_report.json and <out>/unseen_predictions.jsonl (for error analysis).
Needs: onnxruntime, transformers (tokenizer), datasets, scikit-learn, numpy. No torch.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from releval import data as rd  # noqa: E402
from releval.metrics import best_threshold, seq_metrics  # noqa: E402

# Different wording from releval.data.EVASIVE (those were in training).
UNSEEN_EVASIVE = [
    "Hmm, that's an interesting one. I'd need more details before I can say anything useful.",
    "Thank you for your question! We value your feedback and will get back to you soon.",
    "There are several perspectives on this, and every situation is different.",
    "I would recommend speaking with a specialist about this.",
    "Sorry, I'm unable to provide information on that topic right now.",
    "Good question - lots of people wonder about this!",
]

LEN_BUCKETS = [(0, 128, "<=128"), (129, 512, "129-512"), (513, 2048, "513-2048"), (2049, 10 ** 9, ">2048")]


# ----------------------------------------------------------------- building eval rows

def build_rows(items, set_name, rng, evasive_rate=0.1):
    """items: list of (question, answer) where the answer is known relevant."""
    hard = rd.mine_hard_negatives([q for q, _ in items]) if len(items) > 10 else {}
    rows = []
    for i, (q, a) in enumerate(items):
        rows.append({"query": q, "response": a, "label": 1, "set": set_name, "kind": "positive"})
        if i in hard and items[hard[i]][1] != a:
            rows.append({"query": q, "response": items[hard[i]][1], "label": 0, "set": set_name,
                         "kind": "hard_negative"})
        j = rng.randrange(len(items))
        if j != i and items[j][1] != a:
            rows.append({"query": q, "response": items[j][1], "label": 0, "set": set_name,
                         "kind": "random_negative"})
        if rng.random() < evasive_rate:
            rows.append({"query": q, "response": rng.choice(UNSEEN_EVASIVE), "label": 0, "set": set_name,
                         "kind": "evasive"})
    return rows


def load_pair_set(hf_id, n, seed):
    from datasets import load_dataset
    ds = load_dataset(hf_id, "pair", split="train", streaming=True).shuffle(seed=seed, buffer_size=20000)
    out = []
    for r in ds:
        q, a = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
        if q and a:
            out.append((q, a))
        if len(out) >= n:
            break
    return out


def load_fiqa(n, seed):
    from datasets import load_dataset
    queries = load_dataset("BeIR/fiqa", "queries", split="queries")
    corpus = load_dataset("BeIR/fiqa", "corpus", split="corpus")
    qrels = load_dataset("BeIR/fiqa-qrels", split="test")
    qtext = {str(r["_id"]): r["text"] for r in queries}
    ctext = {str(r["_id"]): ((r.get("title") or "") + "\n" + r["text"]).strip() for r in corpus}
    rel = {}
    for r in qrels:
        if r["score"] > 0:
            rel.setdefault(str(r["query-id"]), []).append(str(r["corpus-id"]))
    qids = sorted(q for q in rel if q in qtext)
    random.Random(seed).shuffle(qids)
    items = []
    for qid in qids:
        doc = next((d for d in rel[qid] if d in ctext), None)
        if doc:
            items.append((qtext[qid], ctext[doc]))
        if len(items) >= n:
            break
    return items


def load_golden(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows.append({"query": r["query"], "response": r["response"], "label": int(r["label"]),
                         "set": os.path.basename(path),
                         "kind": r.get("kind") or ("positive" if int(r["label"]) == 1 else "negative")})
    return rows


def drop_seen(rows, train_path):
    """Remove any question that also appears in the training data (normalised match)."""
    if not os.path.exists(train_path):
        print(f"  (no {train_path} found - skipping overlap check)")
        return rows, 0
    seen = set()
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                seen.add(rd.group_key(json.loads(line)["query"]))
    keep = [r for r in rows if rd.group_key(r["query"]) not in seen]
    return keep, len(rows) - len(keep)


# ----------------------------------------------------------------- reporting

def summarize(rows, thr):
    y = np.array([r["label"] for r in rows])
    s = np.array([r["score"] for r in rows])
    out = {"n": len(rows), "at_deployed_threshold": seq_metrics(y, s, thr)}
    pos = y == 1
    out["pass_rate_positives"] = float((s[pos] >= thr).mean()) if pos.any() else float("nan")
    out["catch_rate"] = {}
    for kind in sorted({r["kind"] for r in rows if r["label"] == 0}):
        m = np.array([r["kind"] == kind for r in rows])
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
    print(f"  relevant answers passed: {r['pass_rate_positives']:.1%}")
    for k, v in r["catch_rate"].items():
        print(f"  {k:<16} caught: {v:.1%}")
    if "oracle_threshold" in r:
        o = r["oracle_threshold"]
        print(f"  best threshold for THIS set would be {o['threshold']:.3f} -> F1 {o['f1']:.3f} "
              f"(reference only; a big gap means the threshold needs re-picking for this domain)")
    for b, v in r["by_length"].items():
        print(f"  length {b:<9} n={v['n']:<5} AUC {v['auc']:.3f}  accuracy {v['accuracy']:.3f}")


def print_errors(rows, thr, k=5):
    fr = sorted([r for r in rows if r["label"] == 1 and r["score"] < thr], key=lambda r: r["score"])[:k]
    fa = sorted([r for r in rows if r["label"] == 0 and r["score"] >= thr], key=lambda r: -r["score"])[:k]
    cut = lambda t: (t[:110] + "...") if len(t) > 110 else t  # noqa: E731
    if fr:
        print("  worst false rejects (relevant, scored low):")
        for r in fr:
            print(f"    {r['score']:.3f}  Q: {cut(r['query'])}\n           A: {cut(r['response'])}")
    if fa:
        print("  worst false accepts (irrelevant, scored high):")
        for r in fa:
            print(f"    {r['score']:.3f}  [{r['kind']}] Q: {cut(r['query'])}\n           A: {cut(r['response'])}")


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="export folder (model.int8.onnx, tokenizer, rel_config.json)")
    ap.add_argument("--sets", nargs="+", default=["gooaq", "eli5", "fiqa"],
                    help="gooaq eli5 fiqa, or 'none' to use only --jsonl")
    ap.add_argument("--jsonl", action="append", default=[], help="your own labelled JSONL (repeatable)")
    ap.add_argument("--n", type=int, default=1000, help="questions per built-in set")
    ap.add_argument("--train", default="data/train.jsonl", help="used to drop any question seen in training")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threshold", type=float, default=None, help="override the exported threshold")
    ap.add_argument("--out", default=None, help="default: the model folder")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from releval.infer import RelevanceScorer
    rs = RelevanceScorer(args.model, quantized=not args.fp32)
    thr = args.threshold if args.threshold is not None else rs.thr
    rng = random.Random(args.seed)
    out_dir = args.out or args.model
    print(f"model {args.model} ({'fp32' if args.fp32 else 'int8'}) | threshold {thr:.3f} | window {rs.max_len}")

    rows = []
    for s in [x for x in args.sets if x != "none"]:
        print(f"loading {s} ...")
        items = {"gooaq": lambda: load_pair_set("sentence-transformers/gooaq", args.n, args.seed),
                 "eli5": lambda: load_pair_set("sentence-transformers/eli5", args.n, args.seed),
                 "fiqa": lambda: load_fiqa(args.n, args.seed)}[s]()
        rows += build_rows(items, s, rng)
    for path in args.jsonl:
        rows += load_golden(path)
    if not rows:
        sys.exit("nothing to evaluate: pass --sets and/or --jsonl")

    rows, dropped = drop_seen(rows, args.train)
    print(f"{len(rows)} pairs to score ({dropped} dropped because the question appears in training data)")

    t0 = time.time()
    scores = rs.score_batch([(r["query"], r["response"]) for r in rows])
    el = time.time() - t0
    for r, sc in zip(rows, scores):
        r["score"] = sc["relevancy"]
        r["tokens"] = len(rs.tok(r["query"], r["response"], truncation=False)["input_ids"])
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
