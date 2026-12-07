"""Headless speed test: same engine and batching as the web UI.

    python -m app.bench --halubench 1000                      # downloads HaluBench once, balanced sample
    python -m app.bench --file my_rows.jsonl --batch 64 --metrics faithfulness hallucination
    python -m app.bench --halubench 1000 --batch 1 8 32 128    # compare batch sizes
    python -m app.bench --halubench 1000 --out results.csv     # also save per-row scores
"""
import argparse
import sys
import time
from pathlib import Path

from .engine import METRICS, Engine
from .jobs import Job, JobManager
from .sources import Dataset, HaluBench, normalise, parse_file


def load(args):
    if args.file:
        raw = Path(args.file).read_bytes()
        rows, cols, warnings = normalise(parse_file(args.file, raw))
        for w in warnings:
            print(f"  note: {w}")
        return Dataset(Path(args.file).name, "file", rows[: args.n] if args.n else rows, cols, warnings)
    hb = HaluBench()
    if hb.state["status"] != "ready":
        print("Downloading HaluBench (one time) ...", flush=True)
        hb.start_download()
        while hb.state["status"] == "downloading":
            time.sleep(1)
            print(f"\r  {hb.state['done'] / 1e6:.1f} MB", end="", flush=True)
        print()
        if hb.state["status"] != "ready":
            sys.exit(f"Download failed: {hb.state['error']}")
    rows = hb.sample(args.halubench, args.sources or None, args.seed, balanced=not args.random)
    return Dataset(f"HaluBench {len(rows)}", "halubench", rows, {})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--halubench", type=int, metavar="N", help="sample N HaluBench rows")
    src.add_argument("--file", help="CSV / TSV / JSONL / JSON with query, context, answer columns")
    ap.add_argument("--n", type=int, default=0, help="with --file: only the first N rows")
    ap.add_argument("--sources", nargs="*", help="HaluBench sources, e.g. DROP FinanceBench")
    ap.add_argument("--random", action="store_true", help="HaluBench: random instead of balanced sample")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--metrics", nargs="+", default=list(METRICS), choices=list(METRICS))
    ap.add_argument("--batch", type=int, nargs="+", default=[32], help="one or more batch sizes to compare")
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime threads (default: ORT_THREADS or all cores)")
    ap.add_argument("--warmup", type=int, default=8, help="rows to run first, untimed")
    ap.add_argument("--out", help="save per-row scores of the last run (.csv or .jsonl)")
    args = ap.parse_args()

    t = time.perf_counter()
    engine = Engine(threads=args.threads)
    print(f"Models loaded in {time.perf_counter() - t:.1f}s  |  threads: {engine.threads or 'all cores'}")
    ds = load(args)
    st = ds.stats()
    print(f"Data: {ds.name}  rows={st['rows']:,}  avg chars: query {st['avg_chars']['query']}, "
          f"context {st['avg_chars']['context']}, answer {st['avg_chars']['answer']}")
    if st["sources"]:
        print("  sources: " + ", ".join(f"{k} {v}" for k, v in st["sources"].items()))
    if args.warmup:
        engine.run(ds.rows[: args.warmup], args.metrics)

    manager = JobManager.__new__(JobManager)   # run synchronously, without the background worker
    manager.engine = engine
    print(f"\n{'batch':>6} {'rows':>6} {'total s':>8} {'rows/s':>8} {'ms/row':>8}   " +
          "  ".join(f"{m[:14]:>14}" for m in args.metrics))
    job = None
    for bs in args.batch:
        job = Job(ds, args.metrics, bs)

        def tick(j):
            print(f"\r  ... {j.done:,}/{len(j.rows):,} rows, {j.done / j.elapsed:.1f} rows/s", end="", flush=True)
        manager.run(job, on_batch=tick)
        p = job.progress()["speed"]
        per = "  ".join(f"{(p['per_metric'][m]['rows_per_sec'] or 0):>9.1f} r/s" for m in args.metrics)
        print(f"\r{bs:>6} {job.done:>6} {job.elapsed:>8.2f} {p['rows_per_sec']:>8.1f} {p['ms_per_row']:>8.2f}   {per}")

    s = job.summary()
    print("\nScores (last run):")
    for m in args.metrics:
        v = s["metrics"].get(m, {})
        if v.get("n"):
            print(f"  {METRICS[m]['label']:<18} mean {v['mean']:.3f}   pass rate {v['pass_rate']:.1%}   (n={v['n']})")
    for m, v in s["labels"].items():
        auc = f"{v['auc']:.3f}" if v["auc"] is not None else "n/a"
        print(f"  vs labels · {METRICS[m]['label']:<14} accuracy {v['accuracy']:.1%}  AUC {auc}  "
              f"caught {v['caught']:.1%} of bad answers, false alarms {v['false_alarms']:.1%}")
    if args.out:
        Path(args.out).write_text(job.export_jsonl() if args.out.endswith(".jsonl") else job.export_csv(),
                                  encoding="utf-8")
        print(f"\nSaved per-row scores to {args.out}")


if __name__ == "__main__":
    main()
