# relevance-evals

Answer-relevancy evaluator: a small cross-encoder that reads a **question + answer of up to 8,192 tokens**
and returns a 0–1 relevance score. Training uses the Apple GPU (MPS) automatically when available,
otherwise CPU. Serving uses int8 ONNX on CPU.

## Layout
```
releval/
  data.py       dataset converters, TF-IDF hard-negative mining, evasive negatives
  common.py     device pick (MPS -> CPU), model loading, batching, scoring
  metrics.py    AUC / F1 / dev threshold
  infer.py      RelevanceScorer (ONNX Runtime, windowing past the cap)
scripts/
  build_data.py   1. download + build data/{train,dev,test}.jsonl
  train.py        2. train (optional distillation from a teacher)
  evaluate.py     3. test-set report: overall, by answer length, by source
  export.py       4. ONNX fp32 + int8, checked at 32 to 8,192 tokens
  infer.py        5. score pairs / JSONL / latency benchmark
  eval_unseen.py  6. ONNX model on unseen data: GooAQ, ELI5, FiQA, or your own labelled JSONL
tests/test_offline.py   no torch or downloads needed
```

## Models
| Preset | Model | Size | Window | Role |
| --- | --- | --- | --- | --- |
| `quality` | Alibaba-NLP/gte-reranker-modernbert-base | 149M | 8192 | Teacher, or final model if accuracy matters most |
| `fast` | jhu-clsp/ettin-encoder-32m | 32M | 8K | Recommended student for serving |
| `fastest` | jhu-clsp/ettin-encoder-17m | 17M | 8K | Tightest latency budget |

## Run (MacBook / any machine)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_offline.py

python scripts/build_data.py --profile quick

# smoke test, a few minutes
python scripts/train.py --base fastest --max_train 500 --max_dev 300 --epochs 1 --max_len 256 --out runs/smoke
python scripts/evaluate.py --ckpt runs/smoke/best --max_test 500
python scripts/export.py --ckpt runs/smoke/best --out export/smoke
python scripts/infer.py --model export/smoke --query "How do I reset my password?" \
    --response "Click Forgot password on the sign-in page and follow the emailed link."

# real run: 90% of the loss from the teacher, early stopping (caffeinate keeps a Mac awake)
caffeinate -i python scripts/train.py --base fast --teacher quality --alpha 0.9 \
    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/rel-ettin32
python scripts/evaluate.py --ckpt runs/rel-ettin32/best
python scripts/export.py --ckpt runs/rel-ettin32/best --out export/rel-ettin32
python scripts/infer.py --model export/rel-ettin32 --bench
```
The first lines of `train.py` output show `device: mps` or `device: cpu`. Force CPU with `--device cpu`.

## Splits (stratified + grouped)
- All rows for one question (its answer, hard/random negatives, evasive and concatenated variants) form a
  group, and a group never spans two splits, so there's no leakage.
- Groups are stratified by **dataset x label mix x answer length** (short <300 chars, medium <1500, long)
  and cut at exactly `--dev 0.05 --test 0.05` inside every stratum.
- Official dataset splits (WikiQA, SQuAD validation) are ignored in favour of this single stratified split.
- `--max_train / --max_dev / --max_test` caps are stratified samples too.
- `build_data.py` prints the table and saves `data/split_report.txt`, with warnings for dev/test cells under 30 rows.

## What gets saved
- `runs/<name>/best/`: weights, tokenizer, `rel_meta.json` (dev threshold + dev scores by length).
  Overwritten only when dev AUC improves; checked 4 times per run (`--evals`). `history.json` logs every check.
- `data/_cache/`: tokenized data and teacher scores. A re-run skips the teacher step.
- No mid-run resume: if the run stops, restart it with a new `--out` (the caches make the restart cheaper).

## Knobs
- Faster: `--epochs 1`, `--max_train 30000`, `--max_len 512`
- Early stopping: `--evals 20 --patience 4` = check dev AUC every half epoch, stop after 2 flat epochs
- Memory: batches shrink automatically for long rows and GPU memory is released after every dev check
  and every 200 steps. A batch that still doesn't fit is skipped with a message; if that repeats,
  use `--max_tokens 4096` (or `--grad_ckpt`)
- Serving latency cap: `RelevanceScorer(dir, max_len=2048)`; longer answers are split into windows and the best window wins

## Python API
```python
from releval.infer import RelevanceScorer
rs = RelevanceScorer("export/rel-ettin32")
rs.score("How do I reset my password?", "Click Forgot password ...")
# {"relevancy": 0.97, "is_relevant": True, "windows": 1}   (illustrative numbers)
rs.score_batch([(q1, a1), (q2, a2)])
```

## Your own data
Rows `{"query": ..., "response": ..., "label": 0|1}` in a JSONL file:
`python scripts/build_data.py --extra my_domain.jsonl --extra_weight 3`
