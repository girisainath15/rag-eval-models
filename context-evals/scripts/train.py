"""Step 2 - train the context-relevance model (question <-> retrieved context).
Uses the Apple GPU (MPS) automatically when available, else CPU.

    # recommended: 32M student distilled from the 149M reranker
    python scripts/train.py --base fast --teacher quality --epochs 2 --out runs/ctx-ettin32
    # or fine-tune the 149M reranker itself
    python scripts/train.py --base quality --out runs/ctx-gte
    # longer run with early stopping (checks every half epoch, stops after 2 flat epochs)
    python scripts/train.py --base fast --teacher quality --alpha 0.8 --epochs 10 --lr 6e-5 \
        --evals 20 --patience 4 --out runs/ctx-ettin32-v2
    # if build_data.py ran with --long_train: train on long chunk sets too
    python scripts/train.py --base fast --teacher quality --alpha 0.8 --max_len 4096 --max_tokens 16384 \
        --epochs 10 --evals 20 --patience 4 --out runs/ctx-ettin32-long
    # smoke test (minutes)
    python scripts/train.py --base fastest --max_train 500 --max_dev 300 --epochs 1 --max_len 256 --out runs/smoke
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported MPS ops run on CPU, no crash

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from ctxeval.common import (cache_key, cached_encode, collate, encode_rows, length_buckets,  # noqa: E402
                            load_model, max_positions, model_input_names, pick_device,
                            read_jsonl, resolve, save_model, score_feats, free_memory, token_budget_batches)
from ctxeval.metrics import best_threshold, seq_metrics  # noqa: E402


def report(feats, scores, thr=None):
    y = np.array([int(f["label"]) for f in feats])
    thr = best_threshold(y, scores) if thr is None else thr
    out = {"all": seq_metrics(y, scores, thr)}
    for name, m in length_buckets(feats).items():
        if m.sum() > 20 and len(set(y[m].tolist())) == 2:
            out[name] = seq_metrics(y[m], scores[m], thr)
    return out, thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/ctx")
    ap.add_argument("--base", default="fast", help="quality | fast | fastest | any HF model id")
    ap.add_argument("--teacher", default="", help="distil from this model, e.g. quality")
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of the teacher loss")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"],
                    help="auto = MPS if available, else CPU")
    ap.add_argument("--max_len", type=int, default=1024, help="training length; serving can go to 8192")
    ap.add_argument("--max_batch", type=int, default=32)
    ap.add_argument("--max_tokens", type=int, default=8192, help="tokens per batch; lower if memory is tight")
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--max_dev", type=int, default=3000)
    ap.add_argument("--evals", type=int, default=4, help="dev evaluations per run")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after N dev checks without AUC improvement (0 = off)")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    base = resolve(args.base)

    tok = AutoTokenizer.from_pretrained(base, use_fast=True)
    model = load_model(base).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    names = model_input_names(model)
    print(f"device: {device} | base {base}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params, "
          f"window {max_positions(model)}, training at {args.max_len} tokens")

    tr_rows = read_jsonl(os.path.join(args.data, "train.jsonl"), args.max_train, args.seed)
    dv_rows = read_jsonl(os.path.join(args.data, "dev.jsonl"), args.max_dev, args.seed)
    cdir = os.path.join(args.data, "_cache")
    tr = cached_encode(tok, tr_rows, args.max_len, cdir, "train")
    dv = cached_encode(tok, dv_rows, args.max_len, cdir, "dev")
    L = [len(f["input_ids"]) for f in tr]
    print(f"{len(tr)} train / {len(dv)} dev | tokens median {np.median(L):.0f}, p95 {np.percentile(L, 95):.0f}")

    # ---- distillation targets: scored once by the teacher, cached to disk
    if args.teacher:
        tname = resolve(args.teacher)
        tp = os.path.join(cdir, cache_key("teacher", tname, args.max_len, len(tr_rows),
                                          tr_rows[0]["query"] if tr_rows else "") + ".npy")
        if os.path.exists(tp):
            soft = np.load(tp)
            print(f"teacher scores loaded from cache ({tp})")
        else:
            print(f"scoring {len(tr_rows)} rows with teacher {tname} on {device} (one-off, cached) ...")
            t0 = time.time()
            ttok = AutoTokenizer.from_pretrained(tname, use_fast=True)
            tmodel = load_model(tname).to(device)
            soft = score_feats(tmodel, encode_rows(ttok, tr_rows, args.max_len),
                               ttok.pad_token_id, model_input_names(tmodel))
            np.save(tp, soft)
            del tmodel
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"teacher done in {(time.time() - t0) / 60:.0f} min")
        for f, s in zip(tr, soft):
            f["soft"] = float(s)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    n_batches = len(token_budget_batches(tr, args.max_batch, args.max_tokens, random.Random(0)))
    total = max(1, int(math.ceil(n_batches / args.grad_accum) * args.epochs))
    warm = int(total * args.warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    eval_every = max(1, total // max(1, args.evals))
    print(f"epochs {args.epochs} -> {total} optimizer steps, dev eval every {eval_every}")

    os.makedirs(args.out, exist_ok=True)
    best, step, micro, t0, history = -1.0, 0, 0, time.time(), []
    bad_evals, skipped = 0, 0
    done = False
    while not done:
        for b_idx in token_budget_batches(tr, args.max_batch, args.max_tokens, rng):
            model.train()
            fs = [tr[j] for j in b_idx]
            try:
                logits = model(**collate(fs, tok.pad_token_id, names, device)).logits.squeeze(-1).float()
                y = torch.tensor([f["label"] for f in fs], device=device)
                w = torch.tensor([f["weight"] for f in fs], device=device)
                loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / w.sum()
                if args.teacher:
                    soft_t = torch.tensor([f["soft"] for f in fs], device=device)
                    loss = (1 - args.alpha) * loss + args.alpha * F.binary_cross_entropy_with_logits(logits, soft_t)
                (loss / args.grad_accum).backward()
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                # one oversized batch: drop it, free memory, keep training instead of crashing
                opt.zero_grad(set_to_none=True)
                logits = loss = None
                free_memory(device)
                skipped += 1
                print(f"  out of memory on a batch of {len(fs)} x {max(len(f['input_ids']) for f in fs)} tokens "
                      f"-> skipped ({skipped} so far; lower --max_tokens if this keeps happening)", flush=True)
                continue
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 200 == 0:
                free_memory(device)
            if step % 20 == 0 or step == 1:
                el = time.time() - t0
                print(f"step {step}/{total} loss {loss.item():.4f} {el / step:.2f}s/step "
                      f"ETA {(total - step) * el / step / 60:.0f} min", flush=True)
            last = step >= total
            if last or step % eval_every == 0:
                rep, thr = report(dv, score_feats(model, dv, tok.pad_token_id, names))
                rep_short = {k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)}
                             for k, v in rep.items()}
                history.append({"step": step, **rep_short})
                print(json.dumps(rep_short, indent=1))
                if rep["all"]["auc"] > best:
                    best = rep["all"]["auc"]
                    save_model(model, tok, os.path.join(args.out, "best"),
                               {"base": base, "teacher": args.teacher, "train_max_len": args.max_len,
                                "threshold": thr, "window": max_positions(model), "step": step, "dev": rep})
                    print(f"  saved best (dev AUC {best:.4f}, threshold {thr:.3f})")
                    bad_evals = 0
                else:
                    bad_evals += 1
                    print(f"  no improvement ({bad_evals}/{args.patience or '-'}), best dev AUC {best:.4f}")
                    if args.patience and bad_evals >= args.patience:
                        print(f"early stop at step {step}/{total}: dev AUC flat for {bad_evals} checks")
                        done = True
                        break
            if last:
                done = True
                break
    json.dump(history, open(os.path.join(args.out, "history.json"), "w"), indent=2)
    print(f"done in {(time.time() - t0) / 60:.1f} min | best dev AUC {best:.4f} | {args.out}/best")


if __name__ == "__main__":
    main()
