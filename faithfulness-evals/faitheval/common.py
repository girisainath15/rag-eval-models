"""Device selection, model loading, encoding, batching and scoring (faithfulness)."""
import hashlib
import inspect
import json
import os
import random

import numpy as np
import torch

from .common_light import premise  # noqa: F401  (re-exported)

PRESETS = {
    # teacher: Vectara HHEM-2.1-open, a faithfulness model (flan-t5-base, ~0.1B, custom code)
    "hhem": "vectara/hallucination_evaluation_model",
    # students: ModernBERT-style encoders with an 8K window
    "balanced": "jhu-clsp/ettin-encoder-68m",
    "fast": "jhu-clsp/ettin-encoder-32m",
    "fastest": "jhu-clsp/ettin-encoder-17m",
}


def resolve(name):
    return PRESETS.get(name, name)


def pick_device(pref="auto"):
    """Apple GPU (MPS) when available, otherwise CPU. --device cpu forces CPU."""
    if pref in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref == "mps":
        print("MPS requested but not available -> using CPU")
    return torch.device("cpu")


def load_model(name, attn="sdpa"):
    from transformers import AutoConfig, AutoModelForSequenceClassification
    cfg = AutoConfig.from_pretrained(name)
    # extra = {"reference_compile": False} if cfg.model_type == "modernbert" else {}
    extra = {}
    try:
        return AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=1, ignore_mismatched_sizes=True, attn_implementation=attn, **extra)
    except (TypeError, ValueError):
        return AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=1, ignore_mismatched_sizes=True, **extra)


def save_model(model, tok, out_dir, meta):
    """Save from CPU (safe for MPS-resident weights), then return the model to its device."""
    dev = next(model.parameters()).device
    model.to("cpu")
    model.save_pretrained(out_dir)
    model.to(dev)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "faith_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def max_positions(model):
    return int(getattr(model.config, "max_position_embeddings", 512))


def model_input_names(model):
    params = set(inspect.signature(model.forward).parameters)
    return [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in params]


# ----------------------------------------------------------------- data io

def read_jsonl(path, limit=0, seed=0):
    """Read rows; a limit is applied as a STRATIFIED sample (dataset x label x length)."""
    from .data import stratified_sample
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return stratified_sample(rows, limit, seed) if limit else rows


def cache_key(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:12]


def encode(tok, query, context, response, max_len):
    """Segment A = question + context, segment B = response. Only the context is truncated,
    so the claims being judged are never cut."""
    a, b = premise(query, context), (response or "").strip()
    try:
        enc = tok(a, b, truncation="only_first", max_length=max_len)
    except Exception:
        enc = None
    if enc is None or len(enc["input_ids"]) > max_len:
        enc = tok(a, b, truncation="longest_first", max_length=max_len)
    return enc


def encode_rows(tok, rows, max_len):
    feats = []
    for r in rows:
        e = encode(tok, r.get("query", ""), r["context"], r["response"], max_len)
        f = {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"],
             "label": float(r["label"]), "weight": float(r.get("weight", 1.0)), "source": r.get("source", "?")}
        if "token_type_ids" in e:
            f["token_type_ids"] = e["token_type_ids"]
        feats.append(f)
    return feats


def cached_encode(tok, rows, max_len, cache_dir, tag):
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, cache_key(tag, tok.name_or_path, max_len, len(rows),
                                          rows[0]["response"][:200] if rows else "") + ".pt")
    if os.path.exists(p):
        return torch.load(p, weights_only=False)
    feats = encode_rows(tok, rows, max_len)
    torch.save(feats, p)
    return feats


def collate(feats, pad_id, names, device=None):
    T = max(len(f["input_ids"]) for f in feats)
    out = {}
    for n in names:
        t = torch.full((len(feats), T), pad_id if n == "input_ids" else 0, dtype=torch.long)
        for i, f in enumerate(feats):
            if n in f:
                t[i, :len(f[n])] = torch.tensor(f[n])
        out[n] = t.to(device) if device is not None else t
    return out


def token_cap(L, max_tokens, knee=1024):
    """Tokens allowed in a batch whose longest row has L tokens. Attention memory grows with L^2,
    so past `knee` tokens the cap shrinks as 1/L: a 4096-token row gets 1/4 of the budget."""
    return max_tokens if L <= knee else max(L, int(max_tokens * knee / L))


def token_budget_batches(feats, max_batch, max_tokens, rng, bucket=2000):
    """Shuffle, sort within buckets by length, cap tokens per batch (length-aware, see token_cap)."""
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


@torch.no_grad()
def score_feats(model, feats, pad_id, names, batch_size=32, max_tokens=16384):
    """Sigmoid scores on whatever device the model is on; results back on CPU."""
    model.eval()
    dev = next(model.parameters()).device
    order = sorted(range(len(feats)), key=lambda j: len(feats[j]["input_ids"]))
    scores = np.zeros(len(feats), dtype=np.float32)
    k = 0
    while k < len(order):
        L = len(feats[order[min(k + batch_size, len(order)) - 1]]["input_ids"])
        bs = max(1, min(batch_size, token_cap(L, max_tokens) // max(1, L)))
        idx = order[k:k + bs]
        try:
            logits = model(**collate([feats[j] for j in idx], pad_id, names, dev)).logits.squeeze(-1)
            scores[idx] = torch.sigmoid(logits.float()).cpu().numpy()  # .cpu() inside: MPS reports OOM late
        except RuntimeError as e:
            if not is_oom(e) or bs == 1:
                raise
            free_memory(dev)  # retry the same rows with half the batch (and keep it smaller from now on)
            batch_size, max_tokens = max(1, bs // 2), max(512, max_tokens // 2)
            continue
        k += bs
    free_memory(dev)
    return scores



def is_oom(e):
    """True for GPU out-of-memory errors, including the Mac's late-reported command-buffer variant."""
    m = str(e).lower()
    oom_type = getattr(torch, "OutOfMemoryError", None)
    return (isinstance(oom_type, type) and isinstance(e, oom_type)) or "out of memory" in m or "insufficient memory" in m

def free_memory(device):
    """Hand cached GPU memory back (PyTorch keeps it otherwise, and MPS shares RAM with macOS)."""
    import gc
    gc.collect()
    if getattr(device, "type", str(device)) == "mps":
        torch.mps.empty_cache()


def length_buckets(feats):
    L = np.array([len(f["input_ids"]) for f in feats])
    return {"<=256": L <= 256, "257-1024": (L > 256) & (L <= 1024), "1025-2048": (L > 1024) & (L <= 2048),
            ">2048": L > 2048}


# ----------------------------------------------------------------- teacher

def _hhem_predict_safe(model, pairs, device):
    """model.predict on a batch; on a GPU memory error, halve the batch and retry; a single row
    that still fails runs on the CPU. The .cpu() copy sits INSIDE the try because the Mac GPU
    reports memory errors late, on the first line that reads the result."""
    def run(ps):
        s = model.predict(ps)
        return np.asarray(s.detach().float().cpu() if hasattr(s, "detach") else s, dtype=np.float32).reshape(-1)
    try:
        return run(pairs)
    except RuntimeError as e:  # torch.OutOfMemoryError is a RuntimeError too
        free_memory(device)
        if len(pairs) > 1:
            mid = len(pairs) // 2
            return np.concatenate([_hhem_predict_safe(model, pairs[:mid], device),
                                   _hhem_predict_safe(model, pairs[mid:], device)])
        print(f"  teacher: one row failed on {device} ({str(e)[:60]}...) -> scoring it on CPU", flush=True)
        model.to("cpu")
        try:
            return run(pairs)
        finally:
            model.to(device)


@torch.no_grad()
def teacher_scores(name, rows, device, max_len, batch_size=16, max_tokens=8192, cache_path=None):
    """Faithfulness probabilities from the teacher for each row (1 = supported).
    HHEM uses its own predict() on (premise, hypothesis) pairs; any other id is loaded as a
    1-logit sequence classifier (e.g. a faithfulness model you trained earlier).
    Progress is saved to <cache_path>.partial.npz every 50 batches: a crash resumes from there."""
    if "hallucination_evaluation_model" in name:
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=True).eval()
        try:
            model.to(device)
        except Exception:
            device = torch.device("cpu")
        cap = max_len * 5  # ~chars per token budget: bounds cost on very long contexts
        pairs = [(premise(r.get("query", ""), r["context"])[:cap], r["response"]) for r in rows]
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        # batches by size: ~max_tokens tokens (~4 chars each), shrinking as 1/length past 1024 tokens
        batches, cur, cur_chars = [], [], 0
        for i in order:
            c = len(pairs[i][0]) + len(pairs[i][1])
            budget = token_cap(max(1, c // 4), max_tokens) * 4
            if cur and (len(cur) >= batch_size or cur_chars + c > budget):
                batches.append(cur)
                cur, cur_chars = [], 0
            cur.append(i)
            cur_chars += c
        if cur:
            batches.append(cur)

        out, done = np.zeros(len(pairs), dtype=np.float32), np.zeros(len(pairs), dtype=bool)
        partial = f"{cache_path}.partial.npz" if cache_path else None
        if partial and os.path.exists(partial):
            z = np.load(partial)
            if len(z["out"]) == len(out):
                out, done = z["out"], z["done"]
                print(f"  resuming teacher scoring: {int(done.sum())}/{len(out)} rows already done", flush=True)
        try:
            for b, idx in enumerate(batches):
                if done[idx].all():
                    continue
                out[idx] = _hhem_predict_safe(model, [pairs[i] for i in idx], device)
                done[idx] = True
                if b % 50 == 0:
                    print(f"  teacher {int(done.sum())}/{len(pairs)}", flush=True)
                    free_memory(device)
                    if partial:
                        np.savez(partial, out=out, done=done)
        except BaseException:  # crash or Ctrl+C: keep everything scored so far
            if partial:
                np.savez(partial, out=out, done=done)
                print(f"  saved teacher progress ({int(done.sum())}/{len(pairs)}); re-run the same command to resume")
            raise
        if partial and os.path.exists(partial):
            os.remove(partial)
        return out
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    model = load_model(name).to(device)
    return score_feats(model, encode_rows(tok, rows, max_len), tok.pad_token_id, model_input_names(model))