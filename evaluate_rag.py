import json
import os
import sys
from pathlib import Path

# Everything is resolved relative to this file's folder, so the script uses only the
# code and models that live alongside it (no pip install, no Hugging Face downloads).
HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")

for project in ("relevance-evals", "context-evals", "faithfulness-evals", "hallucination-evals"):
    sys.path.insert(0, str(HERE / project))

from releval.infer import RelevanceScorer
from ctxeval.infer import ContextScorer
from faitheval.infer import FaithfulnessScorer
from halleval.infer import HallucinationScorer

answer_rel = RelevanceScorer(str(HERE / "relevance-evals/export/rel-final"))
context_rel = ContextScorer(str(HERE / "context-evals/export/ctx-final"))
faithful = FaithfulnessScorer(str(HERE / "faithfulness-evals/export/faith-final"))
halluc = HallucinationScorer(str(HERE / "hallucination-evals/export/hall-final"))

def evaluate(question, chunks, answer):
    context = "\n\n".join(chunks)
    return {
        "answer_relevance": answer_rel.score(question, answer),
        "context_relevance": context_rel.score_chunks(question, chunks),
        "faithfulness": faithful.score(context, answer, query=question),
        "hallucination": halluc.detect(context, answer, query=question),
    }

if __name__ == "__main__":
    result = evaluate(
        "When was Acme founded?",
        ["Acme was founded in 1998 in Austin by Jane Ortiz.", "Acme makes industrial sensors."],
        "Acme was founded in 2004 by Jane Ortiz.",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
