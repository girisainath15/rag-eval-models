"""RAG Eval web UI: FastAPI backend + static single-page frontend.

Run:  uvicorn app.server:app --host 0.0.0.0 --port 8000      (from the repo root)
Env:  ORT_THREADS (0 = all cores), MAX_ROWS, MAX_UPLOAD_MB,
      APP_USERNAME + APP_PASSWORD (optional HTTP Basic auth for everything except /healthz)
"""
import asyncio
import base64
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import METRICS, Engine
from .jobs import FLAG_FILTERS, JobManager
from .sources import Dataset, DatasetStore, HaluBench, normalise, parse_file
from .system import Monitor

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
AUTH_USER, AUTH_PASS = os.environ.get("APP_USERNAME", ""), os.environ.get("APP_PASSWORD", "")

state = {}


@asynccontextmanager
async def lifespan(_app):
    t = time.perf_counter()
    state["engine"] = Engine()
    state["jobs"] = JobManager(state["engine"])
    state["datasets"] = DatasetStore()
    state["halubench"] = HaluBench()
    state["monitor"] = Monitor(interval=float(os.environ.get("MONITOR_INTERVAL", "1.0")))
    state["monitor"].listeners.append(state["jobs"].on_sample)
    state["ready_seconds"] = round(time.perf_counter() - t, 2)
    yield


app = FastAPI(title="RAG Eval", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)


@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if AUTH_PASS and request.url.path != "/healthz":
        ok = False
        header = request.headers.get("authorization", "")
        if header.lower().startswith("basic "):
            try:
                user, _, pw = base64.b64decode(header[6:]).decode().partition(":")
                ok = secrets.compare_digest(user, AUTH_USER or user) and secrets.compare_digest(pw, AUTH_PASS)
            except (ValueError, UnicodeDecodeError):
                ok = False
        if not ok:
            return Response("Authentication required", status_code=401,
                            headers={"WWW-Authenticate": 'Basic realm="RAG Eval"'})
    return await call_next(request)


def _job(job_id):
    job = state["jobs"].get(job_id)
    if not job:
        raise HTTPException(404, "Run not found (runs are kept in memory and cleared on restart).")
    return job


def _metrics(names):
    names = [m for m in (names or []) if m in METRICS]
    if not names:
        raise HTTPException(400, "Pick at least one metric.")
    return names


# ---------------------------------------------------------------- pages / health

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/healthz")
def healthz():
    return {"ok": "engine" in state}


@app.get("/api/info")
def info():
    return {**state["engine"].info(), "ready_seconds": state["ready_seconds"], "system": state["monitor"].info(),
            "max_rows": int(os.environ.get("MAX_ROWS", "50000")), "max_upload_mb": MAX_UPLOAD_MB,
            "auth": bool(AUTH_PASS)}


@app.get("/api/models")
def models():
    """Model cards (teachers, students, data, training, results; from app/model_cards.json) + live export details."""
    path = Path(__file__).resolve().parent / "model_cards.json"
    cards = json.loads(path.read_text(encoding="utf-8"))["cards"] if path.exists() else {}
    return {"cards": cards, "live": state["engine"].model_files()}


@app.get("/api/sizing")
def sizing():
    """Measured memory / speed per token window (app/sizing.json, from python -m app.sizing) + this server's settings."""
    from .engine import FULL, FULL_WINDOW_MIN_GB, SMALL, memory_budget
    path = Path(__file__).resolve().parent / "sizing.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for sweep in data.get("sweeps", []):
        for r in sweep["results"]:
            r.pop("verdicts", None)
    e, (ram, where) = state["engine"], memory_budget()
    return {"sweeps": data.get("sweeps", []), "runs": data.get("runs", []),
            "current": {"max_len": e.max_len, "max_batch_tokens": e.max_batch_tokens, "reason": e.limits_reason,
                        "ram_gb": round(ram / 2 ** 30, 1), "ram_source": where, "cpus": state["monitor"].info()["cores"],
                        "auto": {"full_window_min_gb": FULL_WINDOW_MIN_GB, "small": SMALL, "full": FULL}}}


# ---------------------------------------------------------------- single evaluation

class EvalRequest(BaseModel):
    query: str = ""
    chunks: List[str] = Field(default_factory=list)
    answer: str = ""
    metrics: List[str] = Field(default_factory=lambda: list(METRICS))
    explain: bool = False


@app.post("/api/evaluate")
def evaluate(req: EvalRequest):
    metrics = _metrics(req.metrics)
    item = {"query": req.query.strip(), "chunks": [c.strip() for c in req.chunks if c.strip()],
            "answer": req.answer.strip()}
    t = time.perf_counter()
    results, seconds = state["engine"].run([item], metrics, explain=req.explain)
    total = time.perf_counter() - t
    missing = {m: [f for f in METRICS[m]["needs"] if not (item["chunks"] if f == "context" else item[f])]
               for m in metrics if results[0][m] is None}
    return {"results": results[0], "ms": {m: round(s * 1000, 1) for m, s in seconds.items()},
            "total_ms": round(total * 1000, 1), "missing": missing}


# ---------------------------------------------------------------- data sources

@app.post("/api/datasets/upload")
def upload(file: UploadFile = File(...)):
    raw = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB (MAX_UPLOAD_MB).")
    try:
        records = parse_file(file.filename or "upload", raw)
        rows, cols, warnings = normalise(records)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    ds = state["datasets"].add(Dataset(file.filename or "upload", "upload", rows, cols, warnings,
                                       {"bytes": len(raw), "records": len(records)}))
    return ds.summary()


@app.get("/api/datasets/{ds_id}")
def dataset(ds_id: str):
    ds = state["datasets"].get(ds_id)
    if not ds:
        raise HTTPException(404, "Dataset not found; load it again.")
    return ds.summary()


@app.get("/api/samples/halubench")
def halubench_status():
    return state["halubench"].status()


@app.post("/api/samples/halubench/download")
def halubench_download():
    state["halubench"].start_download()
    return state["halubench"].status()


class SampleRequest(BaseModel):
    n: int = 1000
    sources: List[str] = Field(default_factory=list)
    seed: int = 13
    balanced: bool = True


@app.post("/api/samples/halubench/load")
def halubench_load(req: SampleRequest):
    hb = state["halubench"]
    if hb.state["status"] != "ready":
        raise HTTPException(409, "Download HaluBench first.")
    rows = hb.sample(max(1, min(req.n, 50000)), req.sources or None, req.seed, req.balanced)
    if not rows:
        raise HTTPException(400, "No rows match the selected sources.")
    how = "balanced across sources" if req.balanced else "random"
    name = f"HaluBench · {len(rows):,} rows"
    ds = state["datasets"].add(Dataset(name, "halubench", rows,
                                       {"query": "question", "context": "passage", "answer": "answer",
                                        "label": "label (PASS=1)", "source": "source_ds", "id": "id"},
                                       [], {"sampling": how, "seed": req.seed, "sources": req.sources or "all"}))
    return ds.summary()


# ---------------------------------------------------------------- batch runs

class JobRequest(BaseModel):
    dataset_id: str
    metrics: List[str] = Field(default_factory=lambda: list(METRICS))
    batch_size: int = 32
    limit: Optional[int] = None
    name: Optional[str] = None


@app.post("/api/jobs")
def create_job(req: JobRequest):
    ds = state["datasets"].get(req.dataset_id)
    if not ds:
        raise HTTPException(404, "Dataset not found; load it again.")
    job = state["jobs"].submit(ds, _metrics(req.metrics), max(1, min(req.batch_size, 512)),
                               req.limit if req.limit and req.limit > 0 else None, req.name)
    return job.progress()


@app.get("/api/jobs")
def list_jobs():
    return [j.progress() for j in reversed(state["jobs"].jobs.values())]


@app.get("/api/system")
def system(seconds: int = 120):
    """CPU / memory now plus the recent history, for the load meters."""
    return state["monitor"].snapshot(max(10, min(seconds, 300)))


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str, request: Request, start: int = 0):
    """Server-Sent Events while a job runs: `rows` (each finished record, in order), `progress`,
    `system` (CPU / memory sample) and a final `end`. Reconnects resume via Last-Event-ID."""
    job = _job(job_id)
    last = request.headers.get("last-event-id", "")
    sent = int(last) if last.isdigit() else max(0, start)
    monitor = state["monitor"]

    def event(name, data, eid=None):
        return (f"id: {eid}\n" if eid is not None else "") + f"event: {name}\ndata: {json.dumps(data)}\n\n"

    async def gen():
        nonlocal sent
        yield "retry: 2000\n\n"
        last_t = None
        while not await request.is_disconnected():
            done = job.done
            while sent < done:
                upto = min(done, sent + 50)
                yield event("rows", [job.row(i, brief=True) for i in range(sent, upto)], upto)
                sent = upto
            yield event("progress", job.progress())
            s = monitor.latest()
            if s and s["t"] != last_t:
                last_t = s["t"]
                yield event("system", s)
            if job.status not in ("queued", "running") and sent >= job.done:
                yield event("end", {**job.progress(), "summary": job.summary()})
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _job(job_id)
    return {**job.progress(), "summary": job.summary()}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    _job(job_id)
    return state["jobs"].cancel(job_id).progress()


@app.get("/api/jobs/{job_id}/rows")
def job_rows(job_id: str, offset: int = 0, limit: int = 50, q: str = "", flag: str = "",
             sort: str = "index", order: str = "asc"):
    if flag and flag not in FLAG_FILTERS:
        raise HTTPException(400, f"Unknown filter: {flag}")
    return _job(job_id).table(max(0, offset), max(1, min(limit, 500)), q, flag, sort, order)


@app.get("/api/jobs/{job_id}/rows/{index}")
def job_row(job_id: str, index: int):
    job = _job(job_id)
    if not 0 <= index < len(job.rows):
        raise HTTPException(404, "Row not found.")
    return job.row(index)


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str, format: str = "csv"):
    job = _job(job_id)
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in job.name)[:60] or "results"
    if format == "jsonl":
        return Response(job.export_jsonl(), media_type="application/x-ndjson",
                        headers={"Content-Disposition": f'attachment; filename="{stem}-{job.id}.jsonl"'})
    return Response(job.export_csv(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{stem}-{job.id}.csv"'})


@app.exception_handler(Exception)
async def unhandled(_request: Request, exc: Exception):
    return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)
