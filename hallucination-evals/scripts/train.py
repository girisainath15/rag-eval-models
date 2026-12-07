"""Step 2 - train the token-level hallucination detector.
Uses the Apple GPU (MPS) automatically when available, else CPU.

    # recommended: 32M student + LettuceDetect teacher (labels HaluEval rows, softens RAGTruth)
    python scripts/train.py --base fast --teacher lettuce-base --alpha 0.5 --epochs 10 --lr 6e-5 \
        --evals 20 --patience 4 --out runs/hall-ettin32
    # no teacher: gold spans only (RAGTruth + perturbations)
    python scripts/train.py --base fast --epochs 10 --evals 20 --patience 4 --out runs/hall-ettin32-gold
    # smoke test (minutes)
    python scripts/train.py --base fastest --max_train 500 --max_dev 300 --epochs 1 --max_len 512 --out runs/smoke
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from halleval.common import (cache_key, collate, compute_loss, encode_rows, evaluate_feats,  # noqa: E402
                             free_memory, is_oom, has_target, load_model, max_positions, pick_device, predict,
                             read_jsonl, resolve, save_model, seeded, teacher_label, token_budget_batches)
from halleval.metrics import best_token_threshold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/hall")
    ap.add_argument("--base", default="fast", help="balanced | fast | fastest | any HF model id")
    ap.add_argument("--teacher", default="", help="lettuce-base | lettuce-large | any LettuceDetect model id")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="teacher weight on tokens that ALSO have gold labels (teacher-only rows use it fully)")
    ap.add_argument("--pos_weight", type=float, default=2.0, help="extra weight on hallucinated tokens")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--max_batch", type=int, default=32)
    ap.add_argument("--max_tokens", type=int, default=16384)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--max_dev", type=int, default=3000)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--patience", type=int, default=0, help="stop after N dev checks without improvement")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    seeded(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    base = resolve(args.base)
    tok = AutoTokenizer.from_pretrained(base, use_fast=True)
    model = load_model(base).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    print(f"device: {device} | base {base}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params, "
          f"window {max_positions(model)}, training at {args.max_len} tokens")

    tr_rows = read_jsonl(os.path.join(args.data, "train.jsonl"), args.max_train, args.seed)
    dv_rows = read_jsonl(os.path.join(args.data, "dev.jsonl"), args.max_dev, args.seed)
    cdir = os.path.join(args.data, "_cache")
    os.makedirs(cdir, exist_ok=True)

    if args.teacher:  # teacher spans for every training row, computed once and cached
        tname = resolve(args.teacher)
        tp = os.path.join(cdir, cache_key("teacher", tname, len(tr_rows), tr_rows[0]["response"][:200]) + ".json")
        if os.path.exists(tp):
            spans = json.load(open(tp))
            print(f"teacher spans loaded from cache ({tp})")
        else:
            print(f"labelling {len(tr_rows)} rows with teacher {tname} (one-off, cached) ...")
            t0 = time.time()
            spans = teacher_label(tname, tr_rows, device, cache_path=tp)
            json.dump(spans, open(tp, "w"))
            free_memory(device)
            print(f"teacher done in {(time.time() - t0) / 60:.0f} min")
        for r, s in zip(tr_rows, spans):
            r["teacher"] = s

    t0 = time.time()
    tr = [f for f in encode_rows(tok, tr_rows, args.max_len) if has_target(f)]
    dv = [f for f in encode_rows(tok, dv_rows, args.max_len) if f["gold"] is not None or f["label"] == 1]
    L = [len(f["input_ids"]) for f in tr]
    print(f"{len(tr)} train rows with token targets / {len(dv)} dev | tokens median {np.median(L):.0f}, "
          f"p95 {np.percentile(L, 95):.0f} | encoded in {time.time() - t0:.0f}s")
    if not args.teacher:
        print("  (no --teacher: HaluEval hallucinated rows have no span location and are left out)")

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
                b = collate(fs, tok.pad_token_id, device)
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.squeeze(-1).float()
                loss = compute_loss(logits, b, args.alpha, args.pos_weight)
                (loss / args.grad_accum).backward()
                loss_val = float(loss.detach())  # forces the GPU to finish: MPS reports OOM late
            except RuntimeError as e:
                if not is_oom(e):
                    raise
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
                print(f"step {step}/{total} loss {loss_val:.4f} {el / step:.2f}s/step "
                      f"ETA {(total - step) * el / step / 60:.0f} min", flush=True)
            last = step >= total
            if last or step % eval_every == 0:
                probs = predict(model, dv, tok.pad_token_id)
                y = np.concatenate([np.array([f["hard"][i] for i in f["resp_idx"]]) for f in dv if f["gold"] is not None] or [np.zeros(0)])
                p = np.concatenate([pr for f, pr in zip(dv, probs) if f["gold"] is not None] or [np.zeros(0)])
                thr = best_token_threshold(y, p)
                rep = evaluate_feats(dv, probs, thr)
                score = rep["token"].get("f1", 0.0)
                short = {"threshold": round(thr, 3), "token_f1": round(score, 4),
                         "char_span_f1": round(rep["char_span"]["f1"], 4),
                         "response_auc": round(rep.get("response", {}).get("auc", float("nan")), 4)}
                history.append({"step": step, **short})
                print(json.dumps(short))
                if score > best:
                    best, bad_evals = score, 0
                    save_model(model, tok, os.path.join(args.out, "best"),
                               {"base": base, "teacher": args.teacher, "train_max_len": args.max_len,
                                "threshold": thr, "window": max_positions(model), "step": step, "dev": rep})
                    print(f"  saved best (dev token F1 {best:.4f}, threshold {thr:.3f})")
                else:
                    bad_evals += 1
                    print(f"  no improvement ({bad_evals}/{args.patience or '-'}), best dev token F1 {best:.4f}")
                    if args.patience and bad_evals >= args.patience:
                        print(f"early stop at step {step}/{total}")
                        done = True
                        break
            if last:
                done = True
                break
    json.dump(history, open(os.path.join(args.out, "history.json"), "w"), indent=2)
    print(f"done in {(time.time() - t0) / 60:.1f} min | best dev token F1 {best:.4f} | {args.out}/best")


if __name__ == "__main__":
    main()