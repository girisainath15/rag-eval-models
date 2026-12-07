"""Memory and speed sizing: peak RAM and throughput for each token window (MAX_LEN) and tokens per model call
(MAX_BATCH_TOKENS). Every setting runs in a fresh process, so its peak memory is clean (ONNX Runtime keeps the memory
it has allocated until the process exits). Results are merged into app/sizing.json, which the UI's Sizing tab shows.

    python -m app.sizing                                    # 16 covidQA rows (the longest contexts), default settings
    python -m app.sizing --rows 32 --configs 2048:4096 0:16384 --label "my VM"
    docker compose stop && docker compose run --rm rag-eval python -m app.sizing --out /tmp/sizing.json
        (in Docker: stop the server first, since settings that don't fit get killed for memory; app/ is read-only there)

A setting is WINDOW:TOKENS. WINDOW 0 = the models' own 8K window. TOKENS 1 = one sequence per model call, which is
the reference for "did the verdict change": batching changes int8 results slightly.
"""
import argparse
import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "app" / "sizing.json"
DEFAULT_CONFIGS = ["0:1", "0:16384", "4096:8192", "2048:16384", "2048:4096", "1024:2048", "512:2048"]
REFERENCE = (0, 1)


def load_rows(sources, n, seed):
    rows = [json.loads(line) for line in open(ROOT / "samples" / "halubench.jsonl", encoding="utf-8")]
    rows = [r for r in rows if not sources or r["source"] in sources]
    return random.Random(seed).sample(rows, min(n, len(rows)))


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 2 ** 20 if sys.platform == "darwin" else r / 1024, 1)   # bytes on macOS, KB on Linux


# --------------------------------------------------------------------------- child: one setting, fresh process
def child(a):
    os.environ["MAX_LEN"], os.environ["MAX_BATCH_TOKENS"] = str(a.max_len), str(a.batch_tokens)
    import psutil
    from .engine import METRICS, Engine
    t = time.perf_counter()
    eng = Engine()
    load_s = time.perf_counter() - t
    loaded = round(psutil.Process().memory_info().rss / 2 ** 20, 1)
    rows = load_rows(a.sources, a.rows, a.seed)
    items = [{"query": r["query"], "chunks": [r["context"]], "answer": r["answer"]} for r in rows]
    verdicts = {m: "" for m in METRICS}
    t = time.perf_counter()
    for i in range(0, len(items), a.batch):
        res, _ = eng.run(items[i:i + a.batch], list(METRICS))
        for r in res:
            for m in METRICS:
                verdicts[m] += "1" if r[m]["pass"] else "0"
    secs = time.perf_counter() - t
    print(json.dumps({"seconds": round(secs, 2), "rows_per_sec": round(len(items) / secs, 3),
                      "s_per_row": round(secs / len(items), 3), "peak_rss_mb": peak_rss_mb(),
                      "loaded_rss_mb": loaded, "load_seconds": round(load_s, 2), "verdicts": verdicts}))


# --------------------------------------------------------------------------- parent
def environment():
    import onnxruntime
    import psutil
    from .system import cgroup_limits
    cpu_limit, mem_limit = cgroup_limits()
    ram = psutil.virtual_memory().total
    return {"machine": f"{platform.system()} {platform.machine()}", "in_container": Path("/.dockerenv").exists(),
            "cpus": round(cpu_limit, 1) if cpu_limit else os.cpu_count(),
            "ram_gb": round(min(x for x in (mem_limit, ram) if x) / 2 ** 30, 1),
            "onnxruntime": onnxruntime.__version__, "date": date.today().isoformat()}


def dataset_stats(rows, sources, seed):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "faithfulness-evals/export/faith-final/tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    ctx = [len(tok.encode(r["context"], add_special_tokens=False).ids) for r in rows]
    full = [c + len(tok.encode(r["query"] + " " + r["answer"], add_special_tokens=False).ids) for c, r in zip(ctx, rows)]
    chars = [len(r["context"]) for r in rows]
    return {"name": "HaluBench " + ("/".join(sources) if sources else "all sources"), "sources": sources,
            "seed": seed, "rows": len(rows), "avg_context_chars": round(sum(chars) / len(chars)),
            "max_context_chars": max(chars), "avg_tokens": round(sum(full) / len(full)), "max_tokens": max(full),
            "rows_over_2048_tokens": sum(x > 2048 for x in full), "rows_over_8k_tokens": sum(x > 7999 for x in full)}


def dataset_key(d):
    return f"{','.join(d['sources'])}|{d['seed']}|{d['rows']}"


def add_verdict_changes(data):
    """Compare every result's verdicts with the reference setting (8K window, one sequence per call) on the same rows."""
    refs = {}
    for s in data["sweeps"]:
        for r in s["results"]:
            if (r["window"], r["max_batch_tokens"]) == REFERENCE and r.get("verdicts"):
                refs.setdefault(dataset_key(s["dataset"]), r["verdicts"])
    for s in data["sweeps"]:
        ref = refs.get(dataset_key(s["dataset"]))
        for r in s["results"]:
            if ref and r.get("verdicts"):
                ch = {m: sum(x != y for x, y in zip(v, ref[m])) for m, v in r["verdicts"].items() if m in ref}
                r["verdict_changes"], r["verdicts_compared"] = ch, sum(len(v) for v in r["verdicts"].values())
            else:
                r.pop("verdict_changes", None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="WINDOW:TOKENS pairs (window 0 = 8K)")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--sources", nargs="*", default=["covidQA"], help="HaluBench sources (default: covidQA, the longest)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch", type=int, default=32, help="rows per engine call, as in the UI")
    ap.add_argument("--label", default=None, help="name of this machine in the results (default: derived)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per setting")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--max-len", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--batch-tokens", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(a)

    env = environment()
    label = a.label or f"{'Docker' if env['in_container'] else env['machine']} · {env['cpus']} CPUs · {env['ram_gb']} GB"
    rows = load_rows(a.sources, a.rows, a.seed)
    ds = dataset_stats(rows, a.sources, a.seed)
    print(f"{label}\n{ds['rows']} rows of {ds['name']}: avg {ds['avg_tokens']} tokens, max {ds['max_tokens']}\n")
    print(f"{'window':>8} {'tokens/call':>11} {'peak GB':>8} {'rows/s':>7} {'s/row':>6}  status")
    results = []
    for c in a.configs:
        w, bt = (int(x) for x in c.split(":"))
        cmd = [sys.executable, "-m", "app.sizing", "--child", "--max-len", str(w), "--batch-tokens", str(bt),
               "--rows", str(a.rows), "--seed", str(a.seed), "--batch", str(a.batch), "--sources", *a.sources]
        t = time.perf_counter()
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=a.timeout)
            out = p.stdout.strip().splitlines()
            if p.returncode == 0 and out:
                r = {"status": "ok", **json.loads(out[-1])}
            elif p.returncode in (-9, 137):
                r = {"status": "killed (out of memory)"}
            else:
                r = {"status": f"failed (exit {p.returncode})", "error": (p.stderr or "").strip()[-300:]}
        except subprocess.TimeoutExpired:
            r = {"status": f"timeout after {a.timeout} s"}
        if r["status"] != "ok":
            r["after_seconds"] = round(time.perf_counter() - t, 1)
        r = {"window": w, "max_batch_tokens": bt, **r}
        results.append(r)
        gb = f"{r['peak_rss_mb'] / 1024:.2f}" if "peak_rss_mb" in r else "–"
        print(f"{w or 7999:>8} {bt:>11} {gb:>8} {r.get('rows_per_sec', '–'):>7} {r.get('s_per_row', '–'):>6}  {r['status']}",
              flush=True)

    out = Path(a.out)
    data = json.loads(out.read_text()) if out.exists() else {}
    data.setdefault("sweeps", [])
    data.setdefault("runs", [])
    sweep = {"label": label, "env": env, "dataset": ds, "batch": a.batch, "results": results}
    data["sweeps"] = [s for s in data["sweeps"] if not (s["label"] == label and dataset_key(s["dataset"]) == dataset_key(ds))]
    data["sweeps"].append(sweep)
    add_verdict_changes(data)
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
