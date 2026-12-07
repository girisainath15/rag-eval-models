# hallucination-evals

Token-level hallucination detector for RAG: a small encoder that reads
**question (optional) + context + response** and marks **which words of the response** are not
supported by the context. It also gives a response-level score (the highest token probability).
Same workflow as `relevance-evals`, `context-evals` and `faithfulness-evals`.

**Faithfulness vs. hallucination.** `faithfulness-evals` answers "is this response supported?" with one
score (and a per-sentence breakdown). This project answers "which exact words are unsupported?",
the way RAGTruth and LettuceDetect define it, for highlighting in a UI or for precise review.

## Models
| Role | Model | Notes |
| --- | --- | --- |
| Teacher `lettuce-base` | KRLabsOrg/lettucedect-base-modernbert-en-v1 | Token-level detector trained on RAGTruth, MIT, `pip install lettucedetect` |
| Teacher `lettuce-large` | KRLabsOrg/lettucedect-large-modernbert-en-v1 | More accurate, slower |
| Student `fast` | jhu-clsp/ettin-encoder-32m | Default; 8K window |
| Student `balanced` | jhu-clsp/ettin-encoder-68m | More accurate, ~2x latency |
| Student `fastest` | jhu-clsp/ettin-encoder-17m | Tightest latency budget |

The teacher is optional. Without it the student learns from gold spans only (RAGTruth + perturbations).
With it, the teacher also marks where the hallucination is in HaluEval's hallucinated answers, which have
no span annotations, and gives softer targets on RAGTruth.

## Training data
| Source | Token labels |
| --- | --- |
| RAGTruth | human-annotated hallucination spans on real LLM RAG outputs (official test split kept as test) |
| Perturbations (built) | exact span of a changed number / name or an added negation in a clean response |
| HaluEval correct outputs | all tokens clean |
| HaluEval hallucinated outputs | location unknown: used only with `--teacher` |

## Metrics
- **Token F1**: hallucinated tokens found vs. missed.
- **Span F1 (character overlap)**: RAGTruth's span-level metric, comparable to LettuceDetect's numbers.
- **Response level**: AUC / F1 for "is this response hallucinated at all" (score = max token probability).

## Layout
```
halleval/
  data.py        RAGTruth, HaluEval, perturbations, grouped split (RAGTruth official test kept)
  light.py       token targets, span merging, character F1 (torch-free)
  evaluation.py  token / span / response metrics (torch-free)
  common.py      device pick (MPS -> CPU), token classifier, batching, loss, LettuceDetect teacher
  infer.py       HallucinationScorer: detect() -> score + spans (ONNX, long-context windows)
scripts/
  build_data.py   1. download + build data/{train,dev,test}.jsonl
  train.py        2. train (optional teacher, early stopping)
  evaluate.py     3. test report: token / span / response, by dataset and length
  export.py       4. ONNX fp32 + int8, token probabilities checked against PyTorch
  infer.py        5. detect spans (prints the response with [[flagged]] words) / JSONL / bench
  eval_unseen.py  6. HaluBench unseen parts (response level) or your own span-labelled JSONL
tests/test_offline.py   no torch or downloads needed
```

## Memory and restarts
Batches shrink automatically for long rows, GPU memory is released after every dev check and every
200 steps, and a batch that still doesn't fit is skipped with a message (then use `--max_tokens 4096`).
`best/` keeps the best checkpoint; restart with a new `--out`. Teacher spans are cached in `data/_cache`.
