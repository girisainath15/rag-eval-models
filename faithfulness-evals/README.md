# faithfulness-evals

Faithfulness (groundedness) evaluator for RAG: a small cross-encoder that reads
**question (optional) + context + response** and returns a 0–1 score for whether every claim in
the response is supported by the context. For long contexts it also says **which sentence** is
unsupported. Same workflow as `relevance-evals` and `context-evals`.

**Label definition.** Faithful (1) = everything in the response is supported by the context.
Unfaithful (0) = at least one claim is contradicted by, or missing from, the context.
A true fact the context doesn't contain still counts as unfaithful.

## Models
| Role | Model | Size | Notes |
| --- | --- | --- | --- |
| Teacher `hhem` | vectara/hallucination_evaluation_model (HHEM-2.1-open) | ~0.1B (flan-t5-base) | Purpose-built faithfulness model, Apache-2.0, needs `trust_remote_code` |
| Student `fast` | jhu-clsp/ettin-encoder-32m | 32M | Default; 8K window |
| Student `balanced` | jhu-clsp/ettin-encoder-68m | 68M | More accurate, ~2x latency |
| Student `fastest` | jhu-clsp/ettin-encoder-17m | 17M | Tightest latency budget |

## Layout
```
faitheval/
  data.py         RAGTruth (+ sentence rows), HaluEval, ANLI, perturbations, stratified split
  perturb.py      number / entity / negation edits that make a response unfaithful
  common.py       device pick (MPS -> CPU), models, batching, HHEM teacher scoring
  common_light.py torch-free helpers shared with inference
  metrics.py      AUC / F1 / dev threshold
  infer.py        FaithfulnessScorer: score(), explain() per-sentence, score_batch() (ONNX)
scripts/
  build_data.py   1. download + build data/{train,dev,test}.jsonl
  train.py        2. train (distillation from HHEM, early stopping)
  evaluate.py     3. test report by length and by dataset
  export.py       4. ONNX fp32 + int8, checked at 32 to ~8K tokens
  infer.py        5. score / explain / JSONL / latency bench
  eval_unseen.py  6. unseen benchmarks: HaluBench (Finance, PubMed, Covid, DROP), LLM-AggreFact, your JSONL
tests/test_offline.py   no torch or downloads needed
```

## Training data
| Source | Faithful (1) | Unfaithful (0) |
| --- | --- | --- |
| RAGTruth | real LLM RAG answers with no annotated hallucination | answers with human-annotated hallucination spans |
| RAGTruth sentences | single answer sentences outside any span | sentences overlapping a span |
| HaluEval (qa, summarization, dialogue) | correct output | paired hallucinated output |
| ANLI r1–r3 | entailed hypothesis | neutral or contradicted hypothesis |
| Perturbations (built) | – | faithful answer with one number / name changed or a negation added |

Splits are grouped by **context** (RAGTruth has 6 answers per document; they never straddle splits)
and stratified by dataset × label mix × length.

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_offline.py                                    # 7 "ok" lines

python scripts/build_data.py --profile quick
cat data/split_report.txt

# smoke test
python scripts/train.py --base fastest --max_train 500 --max_dev 300 --epochs 1 --max_len 512 --out runs/smoke
python scripts/evaluate.py --ckpt runs/smoke/best --max_test 500

# real run: 90% of the loss from HHEM, early stopping
caffeinate -i python scripts/train.py --base fast --teacher hhem --alpha 0.9 \
    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/faith-ettin32

python scripts/evaluate.py --ckpt runs/faith-ettin32/best
python scripts/export.py --ckpt runs/faith-ettin32/best --out export/faith-ettin32
python scripts/eval_unseen.py --model export/faith-ettin32                  # HaluBench (unseen parts)
python scripts/infer.py --model export/faith-ettin32 \
    --context "Acme was founded in 1998 in Austin by Jane Ortiz." \
    --response "Acme was founded in 2004 by Jane Ortiz." --explain
python scripts/infer.py --model export/faith-ettin32 --bench
```
- Training runs at `--max_len 2048` (contexts are long). Teacher scoring is the slow one-off step; it's cached.
- `--sets aggrefact` needs `huggingface-cli login` and accepting the dataset's terms on its page first.

## Python API
```python
from faitheval.infer import FaithfulnessScorer
fs = FaithfulnessScorer("export/faith-ettin32")
fs.score(context, response, query="optional")   # {"faithfulness": 0.12, "is_faithful": False, "mode": "whole", ...}
fs.explain(context, response, query="optional") # + "sentences": [{"text", "score", "supported"}, ...]
```
Long contexts (past the window) switch automatically to sentence mode: each response sentence is
scored against overlapping context windows; a sentence is supported if any window supports it, and
the response score is its weakest sentence. Pick the threshold on 20–50 of your own labelled examples.

## Your own data
JSONL rows `{"query": optional, "context": ..., "response": ..., "label": 1|0}`:
`python scripts/build_data.py --extra my_domain.jsonl --extra_weight 3`

## Memory and restarts
- Batches shrink automatically for long rows; GPU memory is released after every dev check and every
  200 steps. A batch that still doesn't fit is skipped with a message. If that repeats: `--max_tokens 4096`.
- `best/` keeps the best checkpoint. There's no mid-run resume: restart with a new `--out`; tokenized
  data and teacher scores are cached, so restarts skip those steps.
