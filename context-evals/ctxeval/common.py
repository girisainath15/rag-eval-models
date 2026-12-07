"""Device selection, model loading, encoding, batching and scoring (context relevance)."""
import hashlib
import inspect
import json
import os
import random

import numpy as np
import torch

PRESETS = {
    "quality": "Alibaba-NLP/gte-reranker-modernbert-base",  # 149M, 8192 tokens, already a reranker
    "fast": "jhu-clsp/ettin-encoder-32m",                    # 32M, 8K tokens
    "fastest": "jhu-clsp/ettin-encoder-17m",                 # 17M, 8K tokens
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
    #extra = {"reference_compile": False} if cfg.model_type == "modernbert" else {}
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
    with open(os.path.join(out_dir, "ctx_meta.json"), "w") as f:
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


def encode(tok, query, context, max_len):
    """The query is kept whole; only the context is truncated."""
    try:
        enc = tok(query, context, truncation="only_second", max_length=max_len)
    except Exception:
        enc = None
    if enc is None or len(enc["input_ids"]) > max_len:
        enc = tok(query, context, truncation="longest_first", max_length=max_len)
    return enc


def encode_rows(tok, rows, max_len):
    feats = []
    for r in rows:
        e = encode(tok, r["query"], r["context"], max_len)
        f = {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"],
             "label": float(r["label"]), "weight": float(r.get("weight", 1.0)), "source": r.get("source", "?")}
        if "token_type_ids" in e:
            f["token_type_ids"] = e["token_type_ids"]
        feats.append(f)
    return feats


def cached_encode(tok, rows, max_len, cache_dir, tag):
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, cache_key(tag, tok.name_or_path, max_len, len(rows),
                                          rows[0]["query"] if rows else "") + ".pt")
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
        logits = model(**collate([feats[j] for j in idx], pad_id, names, dev)).logits.squeeze(-1)
        scores[idx] = torch.sigmoid(logits.float()).cpu().numpy()
        k += bs
    free_memory(dev)
    return scores


def free_memory(device):
    """Hand cached GPU memory back (PyTorch keeps it otherwise, and MPS shares RAM with macOS)."""
    import gc
    gc.collect()
    if getattr(device, "type", str(device)) == "mps":
        torch.mps.empty_cache()


def length_buckets(feats):
    L = np.array([len(f["input_ids"]) for f in feats])
    return {"<=256": L <= 256, "257-1024": (L > 256) & (L <= 1024), "1025-4096": (L > 1024) & (L <= 4096),
            ">4096": L > 4096}
