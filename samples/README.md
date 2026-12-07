# Sample data

Test data that ships with the repo, so nothing has to be downloaded to try the UI or benchmark.

| File | Rows | What it is |
|---|---|---|
| `halubench.jsonl` | 14,900 | All of HaluBench, converted to this repo's format. Used by the UI's **HaluBench sample** source and `python -m app.bench --halubench N`. |
| `halubench_1000.csv` | 1,000 | A balanced sample (about 167 rows per source, seed 13) for testing **file upload**. |
| `halubench_1000.jsonl` | 1,000 | The same 1,000 rows as JSONL. |
| `example_chunks.jsonl` | 8 | Hand-written rows with **multi-chunk** contexts (a JSON list, including `{"text": ...}` objects) and alternative column names (`question`, `contexts`, `response`, `category`). Shows the alias detection. Row `ex-4` is a known blind spot of the models: an answer that contradicts an exclusion stated in the context. |

## Format

One object per row (JSONL) or one line per row (CSV):

| Column | Required | Notes |
|---|---|---|
| `query` | for the two relevance metrics | aliases: `question`, `user_input`, `input`, `prompt` |
| `context` | for context relevance, faithfulness, hallucination | a string, or a JSON list of chunks. Aliases: `contexts`, `passage`, `documents`, `retrieved_contexts`, `chunks` |
| `answer` | for answer relevance, faithfulness, hallucination | aliases: `response`, `output`, `generation`, `completion` |
| `label` | optional | `1` / `true` / `PASS` = grounded, `0` / `false` / `FAIL` = hallucinated. A column named `hallucinated` is read the other way round. Enables "agreement with labels" in the UI. |
| `source` | optional | any grouping (dataset, category, ...). Enables the per-source breakdown. Aliases: `source_ds`, `dataset`, `category`, `domain` |
| `id` | optional | shown in the results table |

## HaluBench: attribution and license

`halubench*.jsonl` and `halubench_1000.csv` are derived from **HaluBench** by Patronus AI:
<https://huggingface.co/datasets/PatronusAI/HaluBench>. It is licensed under
**[CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/)**, so it may be used **for non-commercial purposes only**, with attribution.
This license applies to these data files only, not to the code in this repository.

Changes made: the columns were renamed (`question` → `query`, `passage` → `context`, `source_ds` → `source`),
`label` was mapped `PASS` → 1 and `FAIL` → 0, and a balanced 1,000-row subset was drawn. Text is unchanged.

HaluBench draws on HaluEval, RAGTruth, FinanceBench, DROP, CovidQA and PubMedQA. The HaluEval and RAGTruth
parts overlap sources these models were trained on, so treat those two as "seen". The other four are unseen.
