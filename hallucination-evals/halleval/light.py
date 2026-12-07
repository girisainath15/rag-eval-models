"""Torch-free helpers shared by data building, metrics and ONNX inference."""

IGNORE = -100


def premise(query, context):
    """Segment A: the evidence, with the question in front when there is one."""
    q = (query or "").strip()
    return (f"Question: {q}\n" if q else "") + (context or "").strip()


def token_labels(seq_ids, offsets, spans):
    """1 for response tokens overlapping a hallucinated char span, 0 for other response tokens,
    IGNORE for special tokens / the context, and everywhere when spans is None (unknown)."""
    out = [IGNORE] * len(seq_ids)
    if spans is None:
        return out
    for i, (sid, (s, e)) in enumerate(zip(seq_ids, offsets)):
        if sid == 1 and e > s:
            out[i] = int(any(s < se and e > ss for ss, se in spans))
    return out


def token_soft(seq_ids, offsets, soft_spans):
    """Teacher target per response token: the highest confidence of any teacher span it overlaps
    (0.0 if none). -1.0 = no teacher target (context tokens, or row not scored by the teacher)."""
    out = [-1.0] * len(seq_ids)
    if soft_spans is None:
        return out
    for i, (sid, (s, e)) in enumerate(zip(seq_ids, offsets)):
        if sid == 1 and e > s:
            out[i] = max([c for ss, se, c in soft_spans if s < se and e > ss], default=0.0)
    return out


def merge_spans(text, offsets, probs, thr, gap=1):
    """Consecutive response tokens with prob >= thr -> character spans with their max score."""
    spans, cur = [], None
    for (s, e), p in zip(offsets, probs):
        if e <= s:
            continue
        if p >= thr:
            if cur and s - cur["end"] <= gap:
                cur["end"], cur["score"] = int(e), max(cur["score"], float(p))
            else:
                cur = {"start": int(s), "end": int(e), "score": float(p)}
                spans.append(cur)
        else:
            cur = None
    for sp in spans:
        sp["text"], sp["score"] = text[sp["start"]:sp["end"]], round(sp["score"], 4)
    return spans


def char_set(spans):
    out = set()
    for sp in spans:
        s, e = (sp["start"], sp["end"]) if isinstance(sp, dict) else (sp[0], sp[1])
        out.update(range(s, e))
    return out


def char_prf(pred_spans_list, gold_spans_list):
    """Character-overlap precision / recall / F1 over a dataset (the RAGTruth 'span-level' metric)."""
    tp = fp = fn = 0
    for pred, gold in zip(pred_spans_list, gold_spans_list):
        P, G = char_set(pred), char_set(gold)
        tp += len(P & G)
        fp += len(P - G)
        fn += len(G - P)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
