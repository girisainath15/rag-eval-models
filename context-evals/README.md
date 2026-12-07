# context-evals

Context-relevance evaluator for RAG: a small cross-encoder that reads a **question + retrieved
context (one chunk, or several joined, up to ~8K tokens)** and returns a 0–1 score for whether
the context contains what's needed to answer. Same structure as `relevance-evals`: MPS training
when available (else CPU), stratified grouped splits, teacher distillation, int8 ONNX serving.

**Label definition.** Relevant (1) = the context contains information that answers, or directly helps
answer, the question. On-topic but no answer = **not relevant (0)**. That's the mistake retrievers
actually make, so most negatives in the data are that kind.

## Layout
```
ctxeval/
  data.py       converters, hard negatives, multi-chunk sets, stratified split
  common.py     device pick (MPS -> CPU), model loading, batching, scoring
  metrics.py    AUC / F1 / dev threshold
  infer.py      ContextScorer: score(q, context), score_chunks(q, [chunks]) (ONNX, windowing)
scripts/
  build_data.py   1. download + build data/{train,dev,test,test_long}.jsonl
  train.py        2. train (optional distillation, early stopping)
  evaluate.py     3. test report: --split test, or --split test_long (~5k-token chunk sets)
  export.py       4. ONNX fp32 + int8, checked at 32 to ~8K tokens
  infer.py        5. score a context / a chunk list / JSONL / latency bench
  eval_unseen.py  6. ONNX model on unseen BEIR sets (FiQA, SciFact) or your labelled JSONL
tests/test_offline.py   no torch or downloads needed
```

## Training data
| Source | Relevant (1) | Not relevant (0) |
| --- | --- | --- |
| SQuAD v2 | question + its paragraph | **unanswerable** question + its paragraph; another paragraph of the same article |
| MS MARCO v1.1 | passage a human selected to answer | unselected passage from the same search results |
| Natural Questions | answering Wikipedia passage | passage answering the most similar other question; random passage |
| Chunk sets (built) | gold passage hidden among 3–8 distractors | same-size chunk set without the gold passage |

`test_long.jsonl`: chunk sets of ~20k characters (~5k tokens) built only from test questions, to check
the long window. With `--long_train`, long chunk sets are also added to training.

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_offline.py                                   # 7 "ok" lines

python scripts/build_data.py --profile quick
cat data/split_report.txt

# smoke test
python scripts/train.py --base fastest --max_train 500 --max_dev 300 --epochs 1 --max_len 256 --out runs/smoke
python scripts/evaluate.py --ckpt runs/smoke/best --max_test 500

# real run (teacher = the 149M reranker, student = 32M; 90% of the loss from the teacher)
caffeinate -i python scripts/train.py --base fast --teacher quality --alpha 0.9 \
    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/ctx-ettin32

python scripts/evaluate.py --ckpt runs/ctx-ettin32/best                       # regular test set
python scripts/evaluate.py --ckpt runs/ctx-ettin32/best --split test_long     # long chunk sets
python scripts/export.py --ckpt runs/ctx-ettin32/best --out export/ctx-ettin32
python scripts/eval_unseen.py --model export/ctx-ettin32                      # FiQA + SciFact
python scripts/infer.py --model export/ctx-ettin32 --bench
```
Long-context training (optional): `build_data.py --long_train`, then train with
`--max_len 4096 --max_tokens 16384`. Slower; do it if `--split test_long` is clearly weaker than `test`.

## Python API
```python
from ctxeval.infer import ContextScorer
cs = ContextScorer("export/ctx-ettin32")
cs.score(question, joined_context)        # {"context_relevance": 0.91, "is_relevant": True, "windows": 1}
cs.score_chunks(question, chunks)         # per-chunk scores + max / mean / relevant_fraction / best_chunk
```
`max` answers "did retrieval find anything useful?"; `relevant_fraction` answers "how much of the
context is noise?". Pick thresholds on 20–50 of your own labelled examples before relying on them.

## Your own data
JSONL rows `{"query": ..., "context": ..., "label": 0|1}`:
`python scripts/build_data.py --extra my_domain.jsonl --extra_weight 3`

## Memory and restarts
- Batches shrink automatically for long rows; GPU memory is released after every dev check and every
  200 steps. A batch that still doesn't fit is skipped with a message. If that repeats: `--max_tokens 4096`.
- `best/` keeps the best checkpoint. There's no mid-run resume: restart with a new `--out`; tokenized
  data and teacher scores are cached, so restarts skip those steps.
