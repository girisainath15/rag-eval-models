"""Build app/model_cards.json: what the UI's Models page shows about each evaluator.

Run on the machine that trained the models (it reads training artifacts that are not in git):
    python app/build_model_cards.py
Reads, per project: runs/<name>/best/{*_meta.json, test_report.json, test_long_report.json, config.json,
model.safetensors}, data/split_report.txt, export/<name>/{unseen_report.json, model.onnx, model.int8.onnx}.
Missing files are skipped, so it also runs (with less detail) on a plain clone.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "app" / "model_cards.json"

STUDENT = {"name": "jhu-clsp/ettin-encoder-32m", "params": "32M", "url": "https://huggingface.co/jhu-clsp/ettin-encoder-32m"}

CARDS = {
    "answer_relevance": {
        "project": "relevance-evals", "run": "rel-final", "prefix": "rel",
        "task": "Answer relevance", "head": "Sequence classification (1 logit, sigmoid)",
        "input": "question + answer", "output": "0–1 score: does the answer address the question?",
        "teacher": {"name": "Alibaba-NLP/gte-reranker-modernbert-base", "params": "149M", "preset": "quality",
                    "url": "https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base"},
        "other_students": ["jhu-clsp/ettin-encoder-17m"],
        "train_data": ["Natural Questions (long passages)", "MS MARCO v1.1", "WikiQA", "SQuAD v2 sentences",
                       "TF-IDF mined hard negatives", "Evasive-answer templates", "Joined same-question answers"],
        "unseen_data": ["GooAQ", "ELI5", "FiQA (BEIR)"],
        "hyper": {"alpha": 0.9, "epochs": 10, "lr": "6e-5", "evals": 20, "patience": 4},
        "command": "python scripts/build_data.py --profile quick\n"
                   "python scripts/train.py --base fast --teacher quality --alpha 0.9 \\\n"
                   "    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/rel-final\n"
                   "python scripts/evaluate.py --ckpt runs/rel-final/best\n"
                   "python scripts/export.py --ckpt runs/rel-final/best --out export/rel-final\n"
                   "python scripts/eval_unseen.py --model export/rel-final",
    },
    "context_relevance": {
        "project": "context-evals", "run": "ctx-final", "prefix": "ctx",
        "task": "Context relevance", "head": "Sequence classification (1 logit, sigmoid)",
        "input": "question + retrieved context (one chunk, or several joined)",
        "output": "0–1 score per chunk: does it contain what is needed to answer?",
        "teacher": {"name": "Alibaba-NLP/gte-reranker-modernbert-base", "params": "149M", "preset": "quality",
                    "url": "https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base"},
        "other_students": ["jhu-clsp/ettin-encoder-17m"],
        "train_data": ["SQuAD v2 (including unanswerable paragraphs)", "MS MARCO v1.1 passages",
                       "Natural Questions passages", "Built multi-chunk sets (gold passage among 3–8 distractors)"],
        "unseen_data": ["FiQA (BEIR)", "SciFact (BEIR)", "test_long chunk sets (~5K tokens)"],
        "hyper": {"alpha": 0.9, "epochs": 10, "lr": "6e-5", "evals": 20, "patience": 4},
        "command": "python scripts/build_data.py --profile quick\n"
                   "python scripts/train.py --base fast --teacher quality --alpha 0.9 \\\n"
                   "    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/ctx-final\n"
                   "python scripts/evaluate.py --ckpt runs/ctx-final/best\n"
                   "python scripts/evaluate.py --ckpt runs/ctx-final/best --split test_long\n"
                   "python scripts/export.py --ckpt runs/ctx-final/best --out export/ctx-final\n"
                   "python scripts/eval_unseen.py --model export/ctx-final",
    },
    "faithfulness": {
        "project": "faithfulness-evals", "run": "faith-final", "prefix": "faith",
        "task": "Faithfulness", "head": "Sequence classification (1 logit, sigmoid); per-sentence mode for long contexts",
        "input": "question (optional) + context + answer",
        "output": "0–1 score: is every claim supported? Plus which sentence is not.",
        "teacher": {"name": "vectara/hallucination_evaluation_model (HHEM-2.1-open)", "params": "~0.1B (flan-t5-base)",
                    "preset": "hhem", "url": "https://huggingface.co/vectara/hallucination_evaluation_model"},
        "other_students": ["jhu-clsp/ettin-encoder-68m", "jhu-clsp/ettin-encoder-17m"],
        "train_data": ["RAGTruth (whole responses + single sentences)", "HaluEval (qa, summarization, dialogue)",
                       "ANLI r1–r3", "Number / name / negation perturbations"],
        "unseen_data": ["HaluBench (FinanceBench, PubMedQA, CovidQA, DROP)", "LLM-AggreFact (optional, gated)"],
        "hyper": {"alpha": 0.9, "epochs": 10, "lr": "6e-5", "evals": 20, "patience": 4},
        "command": "python scripts/build_data.py --profile quick\n"
                   "python scripts/train.py --base fast --teacher hhem --alpha 0.9 \\\n"
                   "    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/faith-final\n"
                   "python scripts/evaluate.py --ckpt runs/faith-final/best\n"
                   "python scripts/export.py --ckpt runs/faith-final/best --out export/faith-final\n"
                   "python scripts/eval_unseen.py --model export/faith-final",
    },
    "hallucination": {
        "project": "hallucination-evals", "run": "hall-final", "prefix": "hall",
        "task": "Hallucination spans", "head": "Token classification (1 logit per token, sigmoid)",
        "input": "question (optional) + context + answer",
        "output": "Which words of the answer are unsupported; response score = most suspicious token.",
        "teacher": {"name": "KRLabsOrg/lettucedect-base-modernbert-en-v1", "params": "~150M (ModernBERT-base)",
                    "preset": "lettuce-base", "url": "https://huggingface.co/KRLabsOrg/lettucedect-base-modernbert-en-v1"},
        "other_students": ["jhu-clsp/ettin-encoder-68m", "jhu-clsp/ettin-encoder-17m"],
        "train_data": ["RAGTruth hallucination spans (official test split kept for test)",
                       "HaluEval (hallucinated answers located by the teacher)",
                       "Perturbations with exact spans (number / entity / negation)"],
        "unseen_data": ["HaluBench (response level)", "RAGTruth official test (span level)"],
        "hyper": {"alpha": 0.5, "epochs": 10, "lr": "6e-5", "evals": 20, "patience": 4},
        "command": "python scripts/build_data.py --profile quick\n"
                   "python scripts/train.py --base fast --teacher lettuce-base --alpha 0.5 \\\n"
                   "    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/hall-final\n"
                   "python scripts/evaluate.py --ckpt runs/hall-final/best\n"
                   "python scripts/export.py --ckpt runs/hall-final/best --out export/hall-final\n"
                   "python scripts/eval_unseen.py --model export/hall-final",
    },
}

CLASS_KEYS = ("n", "auc", "accuracy", "f1", "precision", "recall")


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def mb(path):
    return round(os.path.getsize(path) / 2 ** 20, 1) if path.exists() else None


def num(v):
    """Round floats; NaN (e.g. AUC on a single-class subset) becomes None so the JSON stays valid."""
    if isinstance(v, float):
        return None if v != v else round(v, 4)
    return v


def pick(d, keys=CLASS_KEYS):
    return {k: num(v) for k, v in (d or {}).items() if k in keys} or None


def splits(path):
    """data/split_report.txt -> totals and per-dataset train/dev/test row counts."""
    if not path.exists():
        return None
    by, total = {}, None
    for line in path.read_text().splitlines()[1:]:
        parts = line.split()
        if not parts or parts[0] in ("dev:", "test:"):
            continue
        if parts[0] == "TOTAL":
            total = {"train": int(parts[1]), "dev": int(parts[2]), "test": int(parts[3])}
            continue
        nums = [p for p in parts[3:6]]
        if len(nums) == 3 and all(n.isdigit() for n in nums):
            d = by.setdefault(parts[0], {"train": 0, "dev": 0, "test": 0})
            for k, n in zip(("train", "dev", "test"), nums):
                d[k] += int(n)
    return {"total": total, "by_dataset": by}


def onnx_details(path):
    try:
        import onnx
    except ImportError:
        return None
    if not path.exists():
        return None
    m = onnx.load(str(path), load_external_data=False)
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    return {"opset": max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")),
            "nodes": len(m.graph.node),
            "quant_ops": {k: v for k, v in ops.items() if "Quant" in k or "Integer" in k},
            "producer": f"{m.producer_name} {m.producer_version}".strip()}


def unseen(report, metric):
    if not report:
        return None
    sets = {}
    for name, s in (report.get("sets") or {}).items():
        if metric == "hallucination":
            row = pick(s.get("response"))
            if row is not None:
                row["n"] = s.get("n")
                row["caught"] = s.get("hallucinated_caught")
                row["clean_accepted"] = s.get("clean_accepted")
        else:
            row = pick(s.get("at_deployed_threshold"))
        if row:
            sets[name] = row
    out = {"sets": sets}
    if report.get("overall"):
        out["overall"] = pick(report["overall"].get("at_deployed_threshold"))
    return out


def test_summary(rep, metric):
    if not rep:
        return None
    if metric == "hallucination":
        a = rep.get("all", {})
        return {"token_f1": round(a.get("token", {}).get("f1", 0), 4),
                "span_f1": round(a.get("char_span", {}).get("f1", 0), 4),
                "response": pick(a.get("response")),
                "by_source": {k: {"token_f1": round(v.get("token", {}).get("f1", 0), 4),
                                  "response_auc": num((v.get("response") or {}).get("auc"))}
                              for k, v in (rep.get("by_source") or {}).items()}}
    return {"all": pick(rep.get("all")),
            "by_source": {k: pick(v) for k, v in (rep.get("by_source") or {}).items()},
            "by_length": {k: pick(v) for k, v in (rep.get("by_length") or {}).items()}}


def main():
    cards = {}
    for metric, c in CARDS.items():
        proj = ROOT / c["project"]
        best = proj / "runs" / c["run"] / "best"
        exp = proj / "export" / c["run"]
        meta = load(best / f"{c['prefix']}_meta.json") or {}
        cfg = load(best / "config.json") or {}
        card = {k: v for k, v in c.items() if k not in ("run", "prefix")}
        card["student"] = STUDENT
        card["training"] = {**c["hyper"], "train_max_len": meta.get("train_max_len"), "best_step": meta.get("step"),
                            "early_stopping": f"dev check every half epoch ({c['hyper']['evals']} over {c['hyper']['epochs']} epochs); "
                                              f"stop after {c['hyper']['patience']} checks without improvement; best checkpoint kept"}
        card["splits"] = splits(proj / "data" / "split_report.txt")
        dev = meta.get("dev") or {}
        card["dev"] = ({"token_f1": round(dev.get("token", {}).get("f1", 0), 4),
                        "span_f1": round(dev.get("char_span", {}).get("f1", 0), 4),
                        "response": pick(dev.get("response"))}
                       if metric == "hallucination" else pick(dev.get("all")))
        card["test"] = test_summary(load(best / "test_report.json"), metric)
        long = load(best / "test_long_report.json")
        if long:
            card["test_long"] = pick(long.get("all"))
        card["unseen"] = unseen(load(exp / "unseen_report.json"), metric)
        card["architecture"] = {k: cfg.get(k) for k in (
            "architectures", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
            "vocab_size", "max_position_embeddings", "global_attn_every_n_layers", "local_attention")} if cfg else None
        card["export"] = {
            "dir": f"{c['project']}/export/{c['run']}",
            "int8_onnx_mb": mb(exp / "model.int8.onnx"), "fp32_onnx_mb": mb(exp / "model.onnx"),
            "checkpoint_mb": mb(best / "model.safetensors"),
            "int8_graph": onnx_details(exp / "model.int8.onnx"),
            "quantization": "Dynamic int8: weights int8, activations quantized per call (DynamicQuantizeLinear + MatMulInteger)",
        }
        cards[metric] = card
    OUT.write_text(json.dumps({"generated_from": "training artifacts (runs/, data/, export/)", "cards": cards},
                              indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
