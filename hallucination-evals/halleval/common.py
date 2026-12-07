"""Device selection, token-classification model, encoding with token labels, batching,
loss, prediction, and LettuceDetect teacher labelling."""
import gc
import hashlib
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from .evaluation import evaluate_feats  # noqa: F401  (re-exported)
from .light import IGNORE, premise, token_labels, token_soft

PRESETS = {
    # teachers: LettuceDetect token-level hallucination detectors (ModernBERT, trained on RAGTruth)
    "lettuce-base": "KRLabsOrg/lettucedect-base-modernbert-en-v1",
    "lettuce-large": "KRLabsOrg/lettucedect-large-modernbert-en-v1",
    # students: ModernBERT-style encoders, 8K window
    "balanced": "jhu-clsp/ettin-encoder-68m",
    "fast": "jhu-clsp/ettin-encoder-32m",
    "fastest": "jhu-clsp/ettin-encoder-17m",
}


def resolve(name):
    return PRESETS.get(name, name)


def pick_device(pref="auto"):
    if pref in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref == "mps":
        print("MPS requested but not available -> using CPU")
    return torch.device("cpu")


def free_memory(device):
    gc.collect()
    if getattr(device, "type", str(device)) == "mps":
        torch.mps.empty_cache()



def is_oom(e):
    """True for GPU out-of-memory errors, including the Mac's late-reported command-buffer variant."""
    m = str(e).lower()
    oom_type = getattr(torch, "OutOfMemoryError", None)
    return (isinstance(oom_type, type) and isinstance(e, oom_type)) or "out of memory" in m or "insufficient memory" in m

def load_model(name, attn="sdpa"):
    """Token classifier with ONE logit per token (hallucinated or not)."""
    from transformers import AutoConfig, AutoModelForTokenClassification
    cfg = AutoConfig.from_pretrained(name)
    # extra = {"reference_compile": False} if cfg.model_type == "modernbert" else {}
    extra = {}
    try:
        return AutoModelForTokenClassification.from_pretrained(
            name, num_labels=1, ignore_mismatched_sizes=True, attn_implementation=attn, **extra)
    except (TypeError, ValueError):
        return AutoModelForTokenClassification.from_pretrained(
            name, num_labels=1, ignore_mismatched_sizes=True, **extra)


def save_model(model, tok, out_dir, meta):
    dev = next(model.parameters()).device
    model.to("cpu")
    model.save_pretrained(out_dir)
    model.to(dev)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "hall_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def max_positions(model):
    return int(getattr(model.config, "max_position_embeddings", 512))


def read_jsonl(path, limit=0, seed=0):
    from .data import stratified_sample
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return stratified_sample(rows, limit, seed) if limit else rows


def cache_key(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:12]


# ----------------------------------------------------------------- encoding

def encode_pair(tok, query, context, response, max_len, **kw):
    """Segment A = question + context, segment B = response; only the context is truncated."""
    a, b = premise(query, context), response
    try:
        enc = tok(a, b, truncation="only_first", max_length=max_len, **kw)
    except Exception:
        enc = None
    if enc is None or len(enc["input_ids"]) > max_len:
        enc = tok(a, b, truncation="longest_first", max_length=max_len, **kw)
    return enc


def encode_row(tok, r, max_len):
    enc = encode_pair(tok, r.get("query", ""), r["context"], r["response"], max_len, return_offsets_mapping=True)
    sids, offs = enc.sequence_ids(), enc["offset_mapping"]
    resp_idx = [i for i, s in enumerate(sids) if s == 1 and offs[i][1] > offs[i][0]]
    return {
        "input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
        "hard": token_labels(sids, offs, r.get("spans")),
        "soft": token_soft(sids, offs, r.get("teacher")),
        "resp_idx": resp_idx, "resp_offsets": [tuple(offs[i]) for i in resp_idx],
        "gold": r.get("spans"), "label": int(r.get("label", 0)), "response": r["response"],
        "weight": float(r.get("weight", 1.0)), "source": r.get("source", "?"),
    }


def encode_rows(tok, rows, max_len):
    return [encode_row(tok, r, max_len) for r in rows]


def has_target(f):
    return any(h != IGNORE for h in f["hard"]) or any(s >= 0 for s in f["soft"])


def collate(feats, pad_id, device=None):
    T = max(len(f["input_ids"]) for f in feats)
    B = len(feats)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    hard = torch.full((B, T), IGNORE, dtype=torch.long)
    soft = torch.full((B, T), -1.0)
    for i, f in enumerate(feats):
        n = len(f["input_ids"])
        ids[i, :n] = torch.tensor(f["input_ids"])
        mask[i, :n] = 1
        hard[i, :n] = torch.tensor(f["hard"])
        soft[i, :n] = torch.tensor(f["soft"])
    w = torch.tensor([f["weight"] for f in feats])
    out = {"input_ids": ids, "attention_mask": mask, "hard": hard, "soft": soft, "w": w}
    return {k: v.to(device) for k, v in out.items()} if device is not None else out


def token_cap(L, max_tokens, knee=1024):
    """Tokens per batch for a longest row of L tokens: shrinks as 1/L past `knee` (attention ~ L^2)."""
    return max_tokens if L <= knee else max(L, int(max_tokens * knee / L))


def token_budget_batches(feats, max_batch, max_tokens, rng, bucket=2000):
    idx = list(range(len(feats)))
    rng.shuffle(idx)
    batches = []
    for i in range(0, len(idx), bucket):
        chunk = sorted(idx[i:i + bucket], key=lambda j: len(feats[j]["input_ids"]))
        cur = []
        for j in chunk:
            L = len(feats[j]["input_ids"])
            if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * L > token_cap(L, max_tokens)):
                batches.append(cur)
                cur = []
            cur.append(j)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def compute_loss(logits, b, alpha, pos_weight):
    """Per response token: hard label (gold spans) and/or soft teacher target.
    Both present -> (1-alpha) * hard + alpha * soft; only one -> that one at full weight."""
    hard_m = (b["hard"] != IGNORE).float()
    soft_m = (b["soft"] >= 0).float()
    w_h = hard_m * torch.where(soft_m > 0, 1.0 - alpha, 1.0)
    w_s = soft_m * torch.where(hard_m > 0, alpha, 1.0)
    row_w = b["w"][:, None]
    l_h = F.binary_cross_entropy_with_logits(logits, b["hard"].clamp(min=0).float(), reduction="none",
                                             pos_weight=torch.tensor(pos_weight, device=logits.device))
    l_s = F.binary_cross_entropy_with_logits(logits, b["soft"].clamp(min=0), reduction="none")
    num = (row_w * (w_h * l_h + w_s * l_s)).sum()
    den = (row_w * (w_h + w_s)).sum().clamp(min=1.0)
    return num / den


@torch.no_grad()
def predict(model, feats, pad_id, max_tokens=16384, batch_size=32):
    """Per example: probabilities of its response tokens (in order)."""
    model.eval()
    dev = next(model.parameters()).device
    order = sorted(range(len(feats)), key=lambda j: len(feats[j]["input_ids"]))
    probs = [None] * len(feats)
    k = 0
    while k < len(order):
        L = len(feats[order[min(k + batch_size, len(order)) - 1]]["input_ids"])
        bs = max(1, min(batch_size, token_cap(L, max_tokens) // max(1, L)))
        idx = order[k:k + bs]
        try:
            b = collate([feats[j] for j in idx], pad_id, dev)
            p = torch.sigmoid(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
                              .logits.squeeze(-1).float()).cpu().numpy()  # .cpu() inside: MPS reports OOM late
        except RuntimeError as e:
            if not is_oom(e) or bs == 1:
                raise
            free_memory(dev)
            batch_size, max_tokens = max(1, bs // 2), max(512, max_tokens // 2)
            continue
        for r, j in enumerate(idx):
            probs[j] = p[r, feats[j]["resp_idx"]]
        k += bs
    free_memory(dev)
    return probs


# ----------------------------------------------------------------- teacher

def teacher_label(name, rows, device, cache_path=None):
    """Run a LettuceDetect model over rows; returns per row a list of [start, end, confidence]
    hallucinated spans in the response (empty list = teacher found nothing; None = row skipped).
    Progress is saved to <cache_path>.partial.json every 500 rows: a crash resumes from there."""
    try:
        from lettucedetect.models.inference import HallucinationDetector
    except ImportError:
        raise SystemExit("teacher needs: pip install lettucedetect")
    try:
        det = HallucinationDetector(method="transformer", model_path=name, device=str(device))
    except TypeError:
        det = HallucinationDetector(method="transformer", model_path=name)
    out = []
    partial = f"{cache_path}.partial.json" if cache_path else None
    if partial and os.path.exists(partial):
        out = json.load(open(partial))
        print(f"  resuming teacher labelling: {len(out)}/{len(rows)} rows already done", flush=True)
    try:
        _label_rows(det, rows, out, partial, device)
    except BaseException:  # crash or Ctrl+C: keep everything labelled so far
        if partial:
            json.dump(out, open(partial, "w"))
            print(f"  saved teacher progress ({len(out)}/{len(rows)}); re-run the same command to resume")
        raise
    if partial and os.path.exists(partial):
        os.remove(partial)
    return out


def _label_rows(det, rows, out, partial, device):
    for i, r in enumerate(rows):
        if i < len(out):
            continue
        args = dict(context=[r["context"]], question=r.get("query") or "", answer=r["response"],
                    output_format="spans")
        try:
            spans = det.predict(**args, min_confidence=0.1)
        except TypeError:
            spans = det.predict(**args)
        except RuntimeError as e:  # e.g. out of memory, or too long for the teacher's window
            print(f"  teacher skipped row {i}: {str(e)[:80]}")
            free_memory(device)
            spans = None
        out.append(None if spans is None else
                   [[int(s["start"]), int(s["end"]), float(s.get("confidence", s.get("hallucination_score", 1.0)))]
                    for s in spans])
        if i % 500 == 0:
            print(f"  teacher {i}/{len(rows)}", flush=True)
            free_memory(device)
            if partial:
                json.dump(out, open(partial, "w"))


def seeded(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)