"""Torch-free metrics over predicted response-token probabilities."""
import numpy as np

from .light import char_prf, merge_spans
from .metrics import seq_metrics, token_metrics


def evaluate_feats(feats, probs, thr):
    """Token-level, character-span-level and response-level metrics (hallucinated = positive)."""
    ty, tp = [], []
    pred_spans, gold_spans, y_resp, s_resp = [], [], [], []
    for f, p in zip(feats, probs):
        hard = np.array([f["hard"][i] for i in f["resp_idx"]])
        if f["gold"] is not None and len(hard):
            ty.append(hard)
            tp.append(p)
            pred_spans.append(merge_spans(f["response"], f["resp_offsets"], p, thr))
            gold_spans.append(f["gold"])
        if f["gold"] is not None or f["label"] == 1:
            y_resp.append(f["label"])
            s_resp.append(float(p.max()) if len(p) else 0.0)
    out = {"token": token_metrics(np.concatenate(ty) if ty else np.zeros(0),
                                  np.concatenate(tp) if tp else np.zeros(0), thr),
           "char_span": char_prf(pred_spans, gold_spans)}
    if len(set(y_resp)) == 2:
        # seq_metrics treats score >= thr as "good"; here a high score means hallucinated,
        # so flip both: violation (= hallucinated) <=> max token prob >= thr
        y, s = np.array(y_resp), np.array(s_resp)
        out["response"] = seq_metrics(1 - y, 1 - s, 1 - thr)
        out["response"]["note"] = "violation = hallucinated response; score = max token probability"
    return out
