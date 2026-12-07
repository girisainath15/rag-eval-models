# rag-eval-models

Four small (32M-parameter) evaluators for RAG pipelines. They are distilled from larger teacher
models and served as int8 ONNX on CPU with no torch, an 8K-token window, and about 31 MB per model.

| Metric | Project | Input | Output |
|---|---|---|---|
| Answer relevance | [`relevance-evals`](relevance-evals) | question + answer | 0–1 score: does the answer address the question? |
| Context relevance | [`context-evals`](context-evals) | question + retrieved chunks | per-chunk scores + max / mean / relevant fraction |
| Faithfulness | [`faithfulness-evals`](faithfulness-evals) | question + context + answer | 0–1 score: is every claim supported? (per-sentence for long contexts) |
| Hallucination | [`hallucination-evals`](hallucination-evals) | question + context + answer | which exact words of the answer are unsupported |

## Quick start: clone and run

```bash
git clone https://github.com/girisainath15/rag-eval-models.git
cd rag-eval-models
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python evaluate_rag.py
```

`evaluate_rag.py` loads the four models from `*-evals/export/*-final/` relative to its own folder,
so it runs from any working directory, needs no `pip install` of the packages, and never downloads anything.
Example output (abridged):

```json
{
  "answer_relevance":  { "relevancy": 0.9918, "is_relevant": true },
  "context_relevance": { "max": 0.9735, "mean": 0.7655, "relevant_fraction": 0.5, "best_chunk": 0 },
  "faithfulness":      { "faithfulness": 0.0332, "is_faithful": false },
  "hallucination":     { "hallucination_score": 0.9491, "is_hallucinated": true,
                         "spans": [{ "text": "Acme was founded in 2004 by Jane Ortiz.", "score": 0.9491 }] }
}
```

Use it from your own code:

```python
from evaluate_rag import evaluate
evaluate(question, chunks, answer)   # chunks: list[str] of retrieved passages
```

## Web UI

A browser UI and API for the four evaluators:

- **Evaluate**: type a query, context chunks and an answer, pick metrics, and see scores against
  thresholds, per-chunk relevance, a per-sentence faithfulness breakdown and highlighted hallucinated words.
- **Batch & speed**: upload a CSV / TSV / JSONL / JSON file, or sample the bundled HaluBench data, then run it.
  You get live **CPU and memory meters** (whole machine, this server, per core, 2-minute history) and
  **results streamed record by record** as they finish. Throughput, ms per row, latency p50/p95, time per
  metric, and average and peak CPU and memory are recorded for every run, and a run history lets you compare speeds.
- **Results**: pass rates, accuracy / AUC against labels (when the file has a `label` column), a per-source
  breakdown, a searchable, filterable and sortable table, full-row details with highlights, and CSV / JSONL download.
- **Models**: a reference page for each evaluator. It covers:
  - the teacher and student, the training datasets with train / dev / test row counts, the training command and hyperparameters
  - dev, test and unseen-data results, broken down by source
  - the exported ONNX files and their sizes, the config and threshold, and the ONNX inputs and outputs
- **Sizing**: measured peak memory and speed for each token window (sequence length), and how many records each
  measurement used. It also shows which settings fit which VM size, and the window this server picked and why.

### Run it locally

```bash
git clone https://github.com/girisainath15/rag-eval-models.git
cd rag-eval-models
python3 -m venv .venv && source .venv/bin/activate
pip install -r app/requirements.txt           # inference deps + fastapi, uvicorn, python-multipart, psutil
uvicorn app.server:app --port 8000            # run from the repo root
```

Open <http://localhost:8000>. The status in the top right turns green ("4 models ready") after about 1 second.

### Try it

1. **Evaluate** tab: choose the example *One claim not supported*, tick *Per-sentence faithfulness breakdown*,
   then click **Evaluate**. The invented claim is flagged and highlighted.
2. **Batch & speed** tab → **Upload a file** → `samples/halubench_1000.csv`. Check the detected columns and the preview.
   Pick a batch size (1 = one record at a time, 32 = higher throughput), and leave *Rows* empty for all 1,000
   or enter e.g. `100` for a quick run. Click **Run evaluation**, then watch the System load meters and the Live results table.
3. **Results** tab: summary, agreement with labels, by-source table, filters (e.g. *Hallucinated*, *Faithfulness ≠ label*),
   click any row for details (← / → to move), download CSV / JSONL.
4. Instead of uploading, **HaluBench sample** draws N rows from the bundled 14,900, balanced across the sources you select.

Headless speed test with the same engine, e.g. on a VM over SSH:

```bash
python -m app.bench --file samples/halubench_1000.jsonl --batch 32
python -m app.bench --halubench 1000 --batch 1 8 32 128          # compare batch sizes
python -m app.bench --halubench 500 --sources DROP pubmedQA --out scores.csv
```

The API is documented at <http://localhost:8000/api/docs>.

### Speed and memory: what to expect

Memory depends almost entirely on the **sequence length**: the tokens of query + context + answer, capped by the token
window (`MAX_LEN`). Longer contexts are split into overlapping windows. Measured with `python -m app.sizing`. Each
setting ran in a fresh process on the same 16 covidQA rows (HaluBench's longest contexts: average 3.7K tokens,
longest 5.7K), all 4 metrics, 10 CPUs:

| Window / tokens per call | Peak memory, macOS 24 GB | Peak memory, Docker 8 GB VM | Speed | Verdicts changed (of 64) |
|---|---|---|---|---|
| 8K / 16384 (`auto` with 14 GB or more) | 7.3 GB | out of memory | 0.30 rows/s | 0 |
| 4096 / 8192 | 10.7 GB | out of memory | 0.34 rows/s | 4 |
| 2048 / 16384 | 9.1 GB | out of memory | 0.53 rows/s | 9 |
| **2048 / 4096** (`auto` under 14 GB) | 3.1 GB | 2.6 GB | 0.41–0.58 rows/s | 9–10 |
| 1024 / 2048 | 1.3 GB | 1.0 GB | 0.64–0.84 rows/s | 16–19 |
| 512 / 2048 | 1.0 GB | 0.7 GB | 0.91–1.09 rows/s | 18–20 |

"Verdicts changed" counts pass/fail decisions (4 metrics × 16 rows) that differ from the full 8K window run one
sequence per call. Smaller windows are faster and need far less memory. But the model sees less of a long context
at once, so context relevance and faithfulness verdicts on long rows change. Answer relevance never changed: it does
not read the context. Rows shorter than the window are unaffected. **When long documents matter, use 16 GB or more.**

Other measurements:

| Input | Speed | Peak memory |
|---|---|---|
| One short query / context / answer (Evaluate tab) | ~30–40 ms total | ~0.4 GB |
| 8 short multi-chunk rows (`samples/example_chunks.jsonl`) | ~27 rows/s | ~0.35 GB (server, after the run) |
| 24 mixed HaluBench rows, 8K window (macOS) | 1.1 rows/s | 10.3 GB |
| The same 24 rows, 8K window (Docker, 8 GB VM) | killed: out of memory | 7.4 GB at the kill |

All 1,000 rows of `halubench_1000.csv` take roughly 10–15 minutes on a 10-core laptop (estimated from partial runs).
The 167 covidQA rows (median 16K characters) take most of that time. For a quick test, deselect covidQA in the
HaluBench sample, or set *Rows*. Peak memory stays allocated after a run, because ONNX Runtime keeps its buffers,
so size the machine for the peak. Batched scores can also differ slightly from one-at-a-time scoring, because the
int8 models quantize activations per model call. The UI's **Sizing** tab shows all of this, plus the window this server chose.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | Docker only: port inside the container |
| `ORT_THREADS` | `0` | ONNX Runtime threads; 0 = all cores |
| `MAX_LEN` | `auto` | Token window. `auto` = the models' 8K window when the server has at least 14 GB (container limit or RAM), else 2048. `0` = always 8K. Smaller = much less memory on long contexts; verdicts on long rows can change |
| `MAX_BATCH_TOKENS` | `auto` | Tokens per model call. `auto` = 16384 with at least 14 GB, else 4096 |
| `MAX_ROWS` | `50000` | Rows kept per uploaded file |
| `MAX_UPLOAD_MB` | `200` | Upload size limit |
| `APP_USERNAME`, `APP_PASSWORD` | unset | Set both to require a login (HTTP Basic) for everything except `/healthz` |

Runs are kept in memory (the last 30) and cleared when the server restarts. Download results you want to keep.

#### Batch size vs `MAX_BATCH_TOKENS`

These are two different knobs:

| Setting | Where | Counts | What it controls |
|---|---|---|---|
| **Batch size** | UI "Batch size", API `batch_size`, `python -m app.bench --batch` | **records** (rows) | How many rows the server takes at a time: how often live results and progress update. It barely affects memory. |
| **`MAX_BATCH_TOKENS`** | environment variable | **tokens** | How many tokens go into one model call. The text of those rows is cut into calls of at most this many tokens (at least 1 sequence, at most 64). **This drives peak memory.** |

Example: 32 long rows, a 2048-token window and `MAX_BATCH_TOKENS=4096` go through the model two windows at a time.
In an 8 GB VM that peaked at 2.6 GB. With 16384 tokens per call (eight windows at a time), the server ran out
of memory and was killed. Speed was about the same either way.

Both `MAX_LEN` and `MAX_BATCH_TOKENS` default to `auto`, which looks at the server's memory (the container limit
if one is set, else RAM):

| Server memory | Window (`MAX_LEN`) | Tokens per call (`MAX_BATCH_TOKENS`) | Long contexts peak at | Verdicts vs full 8K window |
|---|---|---|---|---|
| 14 GB or more | 8K (`0`) | 16384 | ~7.3 GB (up to ~10–14 GB on the very longest rows) | unchanged |
| under 14 GB | 2048 | 4096 | ~2.6–3.1 GB | ~1 in 7 changed on long documents (9–10 of 64) |

Setting either variable to a number overrides `auto`. The chosen values are printed at startup
(`[engine] window ...`) and shown on the **Sizing** tab and in the tooltip of the status pill.

## Deploy on a VM with Docker

The image runs the UI, the API and all four models on CPU. No GPU, torch or internet access is needed at
runtime; the models and sample data are inside the image.

**VM size:** 4+ vCPUs (more cores = faster). Memory:
- **16 GB** (or more) to use the models' full 8K-token window on long contexts.
- **8 GB** works with the default `MAX_LEN=auto`. On a machine under 14 GB it switches to 2048-token windows and 4096
  tokens per model call: the longest HaluBench contexts then peak at about 3 GB instead of being killed for running out of memory.
  The cost: on long documents about 1 in 7 pass/fail verdicts differ from the full 8K window. Short inputs are unaffected.
  **If long documents matter, use 16 GB.** See [Batch size vs `MAX_BATCH_TOKENS`](#batch-size-vs-max_batch_tokens).

The UI's **Sizing** tab has the measured numbers. The image is about 1 GB on disk.

**1. Install Docker and git** (Ubuntu / Debian):

```bash
sudo apt-get update && sudo apt-get install -y git curl
curl -fsSL https://get.docker.com | sudo sh            # Docker Engine + compose plugin
sudo usermod -aG docker $USER && newgrp docker          # use docker without sudo
```

**2. Clone and start:**

```bash
git clone https://github.com/girisainath15/rag-eval-models.git
cd rag-eval-models
docker compose up -d --build                            # first build takes a few minutes
docker compose ps                                       # wait for STATUS "healthy"
curl http://localhost:8000/healthz                      # {"ok":true}
```

Build on the VM itself: that gives an image for the VM's CPU architecture (x86-64 or ARM).

**Without compose**, the same thing with plain Docker:

```bash
docker build -t rag-eval .
docker run -d --name rag-eval -p 8000:8000 --restart unless-stopped rag-eval
# optional: -e MAX_LEN=0 -e MAX_BATCH_TOKENS=16384      force the full 8K window (needs ~16 GB)
# optional: -e APP_USERNAME=me -e APP_PASSWORD=secret   require a login
# optional: --cpus 4 --memory 8g                         cap resources (auto then sizes for 8 GB)
docker logs rag-eval | grep engine                       # the window it picked
docker rm -f rag-eval                                    # stop and remove
```

**Change settings with compose:** edit the `environment:` block in `docker-compose.yml` (for example
`MAX_LEN: "0"` and `MAX_BATCH_TOKENS: "16384"` to force the full window, or the login variables), then run
`docker compose up -d` to recreate the container.

**3. Open it:** http://&lt;vm-ip&gt;:8000. Allow inbound TCP 8000 in the VM's firewall or cloud security group
(`sudo ufw allow 8000/tcp` with ufw). On a public IP, **turn on the login** first: uncomment `APP_USERNAME`
and `APP_PASSWORD` in `docker-compose.yml`, set your own values, and run `docker compose up -d`.
Alternatively, keep the port closed and use an SSH tunnel: `ssh -L 8000:localhost:8000 user@vm-ip`, then open http://localhost:8000.

**4. Test it:** the same steps as [Try it](#try-it). To upload a file from your laptop, use the browser.
Check which token window the server picked for this VM's memory (also shown on the **Sizing** tab):

```bash
docker compose logs | grep engine     # e.g. [engine] window 2048, 4096 tokens per call (auto: 7.7 GB RAM < 14 GB)
```

For a headless benchmark, or to measure memory per window on this VM, inside the container:

```bash
docker compose exec rag-eval python -m app.bench --file samples/halubench_1000.jsonl --batch 32

# memory per window: stop the server first, since settings that don't fit get killed for memory
docker compose stop
docker compose run --rm rag-eval python -m app.sizing --out /tmp/sizing.json   # ~5-10 min, prints a table
docker compose start
```

**Day-to-day:**

```bash
docker compose logs -f                                  # server logs
docker stats rag-eval                                   # container CPU / memory
docker compose down                                     # stop
git pull && docker compose up -d --build                # update to the latest version
```

To cap resources, uncomment `cpus` / `mem_limit` in `docker-compose.yml`. The UI's meters then report against those limits.
If you use a reverse proxy (nginx, Caddy), turn off response buffering for `/api/jobs/*/stream` (the live
results use Server-Sent Events). The server already sends `X-Accel-Buffering: no` for nginx.

## Sample data

`samples/` holds the full HaluBench set (14,900 rows), a balanced 1,000-row sample as CSV and JSONL, and a
small multi-chunk example. See [samples/README.md](samples/README.md) for the file format. HaluBench is
**CC BY-NC 2.0 (non-commercial use only)**; attribution is in that file.

## What's in the repo

```
evaluate_rag.py              runs all four evaluators on one (question, chunks, answer)
requirements.txt             inference-only dependencies
app/                         web UI + API (FastAPI) and the CLI benchmark
  engine.py                  batched scoring with the four ONNX models
  jobs.py, sources.py        batch runs, file parsing, HaluBench sampling
  system.py                  CPU / memory sampling (container-aware)
  server.py, static/         API, Server-Sent Events stream, single-page UI (no CDN; works offline)
  bench.py                   python -m app.bench
  sizing.py, sizing.json     memory / speed per token window (python -m app.sizing), shown on the Sizing tab
  model_cards.json           training facts shown on the Models page (built by build_model_cards.py)
  requirements.txt           UI dependencies
samples/                     test data (see samples/README.md)
Dockerfile, docker-compose.yml, .dockerignore
<project>-evals/
  <pkg>/                     library code (data, training helpers, metrics, ONNX inference)
  scripts/                   build_data -> train -> evaluate -> export -> infer -> eval_unseen
  tests/test_offline.py      quick checks, no torch or downloads needed
  requirements.txt           training + export dependencies
  export/<name>-final/       model.int8.onnx, tokenizer, *_config.json (threshold), unseen_report.json
```

Not included (regenerated by the scripts): training data (`data/`), PyTorch checkpoints (`runs/`),
fp32 `model.onnx` (over GitHub's 100 MB file limit), and unseen-set prediction dumps.

### Known model behaviour

- Faithfulness and hallucination reliably catch **added or changed facts** (wrong numbers, invented claims)
  but can miss answers that **contradict an exclusion** stated in the context (for example "covers water
  damage" when the context says it does not).
- The context-relevance threshold (0.89) is strict: clearly relevant passages scoring around 0.8 are marked
  "not relevant". Tune it on your own labelled examples if needed (`context-evals/export/ctx-final/ctx_config.json`).

## Models

| Project | Teacher | Student (shipped) |
|---|---|---|
| relevance-evals | Alibaba-NLP/gte-reranker-modernbert-base (149M) | jhu-clsp/ettin-encoder-32m |
| context-evals | Alibaba-NLP/gte-reranker-modernbert-base (149M) | jhu-clsp/ettin-encoder-32m |
| faithfulness-evals | vectara/hallucination_evaluation_model (HHEM-2.1-open) | jhu-clsp/ettin-encoder-32m |
| hallucination-evals | KRLabsOrg/lettucedect-base-modernbert-en-v1 | jhu-clsp/ettin-encoder-32m |

The decision threshold for each model is in its `*_config.json`. Results on data the model never saw are in
`export/*-final/unseen_report.json`. The UI's **Models** tab shows the full picture for each model: datasets, split sizes,
training settings, results and export details.

The training artifacts are not in git: `runs/` (checkpoints, history) and `data/` (built datasets). After retraining, refresh
the Models page data on the training machine with `python app/build_model_cards.py`, which rewrites `app/model_cards.json`.

## Training and export

Each project trains on Apple GPU (MPS) when available, otherwise CPU. Run from inside the project folder.
Each one's own README has full details (datasets, splits, flags).

```bash
cd relevance-evals            # or context-evals / faithfulness-evals / hallucination-evals
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_offline.py
python scripts/build_data.py --profile quick   # downloads datasets -> data/{train,dev,test}.jsonl
```

The runs that produced the shipped models (`caffeinate -i` keeps a Mac awake; drop it elsewhere):

```bash
# relevance-evals
caffeinate -i python scripts/train.py --base fast --teacher quality --alpha 0.9 \
    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/rel-final
python scripts/evaluate.py   --ckpt runs/rel-final/best
python scripts/export.py     --ckpt runs/rel-final/best --out export/rel-final
python scripts/eval_unseen.py --model export/rel-final

# context-evals
caffeinate -i python scripts/train.py --base fast --teacher quality --alpha 0.9 \
    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/ctx-final
python scripts/evaluate.py   --ckpt runs/ctx-final/best
python scripts/evaluate.py   --ckpt runs/ctx-final/best --split test_long
python scripts/export.py     --ckpt runs/ctx-final/best --out export/ctx-final
python scripts/eval_unseen.py --model export/ctx-final

# faithfulness-evals
caffeinate -i python scripts/train.py --base fast --teacher hhem --alpha 0.9 \
    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/faith-final
python scripts/evaluate.py   --ckpt runs/faith-final/best
python scripts/export.py     --ckpt runs/faith-final/best --out export/faith-final
python scripts/eval_unseen.py --model export/faith-final

# hallucination-evals
caffeinate -i python scripts/train.py --base fast --teacher lettuce-base --alpha 0.5 \
    --epochs 10 --lr 6e-5 --evals 20 --patience 4 --out runs/hall-final
python scripts/evaluate.py   --ckpt runs/hall-final/best
python scripts/export.py     --ckpt runs/hall-final/best --out export/hall-final
python scripts/eval_unseen.py --model export/hall-final
```

> **Known issue: relevance-evals data building.** `relevance-evals/releval/data.py` currently holds a copy of
> the faithfulness data module, so `build_data.py` / `tests/test_offline.py` in `relevance-evals` fail until the
> relevance data code (NQ, MS MARCO, WikiQA, SQuAD converters, hard-negative mining, evasive negatives) is restored.
> The shipped relevance model and `evaluate_rag.py` are unaffected, and the other three projects train normally.

`export.py` writes both `model.onnx` (fp32) and `model.int8.onnx` (what `evaluate_rag.py` loads) into
`export/<name>-final/`, which is exactly where `evaluate_rag.py` looks, so a retrained model is picked up
with no code changes. For a quick end-to-end check first, use a smoke run, e.g.
`python scripts/train.py --base fastest --max_train 500 --max_dev 300 --epochs 1 --max_len 512 --out runs/smoke`.
