"""Metrics. For both sequence tasks we report detection quality on the *violation* class
(unfaithful / irrelevant), because that is what a guardrail has to catch."""
import numpy as np


def best_threshold(y_good, score, grid=200):
    """Threshold t such that 'score < t' flags a violation; maximises violation-class F1."""
    y_bad = 1 - np.asarray(y_good)
    score = np.asarray(score)
    cands = np.unique(np.quantile(score, np.linspace(0, 1, grid)))
    best_t, best_f1 = 0.5, -1.0
    for t in cands:
        f1 = _f1(y_bad, (score < t).astype(int))
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def _f1(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def seq_metrics(y_good, score, thr=0.5):
    from sklearn.metrics import roc_auc_score
    y_good, score = np.asarray(y_good), np.asarray(score)
    y_bad, pred_bad = 1 - y_good, (score < thr).astype(int)
    tp = int(((pred_bad == 1) & (y_bad == 1)).sum())
    fp = int(((pred_bad == 1) & (y_bad == 0)).sum())
    fn = int(((pred_bad == 0) & (y_bad == 1)).sum())
    out = {
        "n": int(len(y_good)),
        "violation_rate": float(y_bad.mean()) if len(y_bad) else 0.0,
        "threshold": float(thr),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": _f1(y_bad, pred_bad),
        "accuracy": float((pred_bad == y_bad).mean()) if len(y_bad) else 0.0,
    }
    out["auc"] = float(roc_auc_score(y_good, score)) if len(set(y_good.tolist())) == 2 else float("nan")
    return out


def token_metrics(y, prob, thr=0.5):
    y, prob = np.asarray(y), np.asarray(prob)
    if len(y) == 0:
        return {"n_tokens": 0}
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"n_tokens": int(len(y)), "pos_rate": float(y.mean()), "threshold": float(thr),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "f1": _f1(y, pred)}


def best_token_threshold(y, prob):
    y, prob = np.asarray(y), np.asarray(prob)
    if len(y) == 0:
        return 0.5
    best_t, best = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 37):
        f = _f1(y, (prob >= t).astype(int))
        if f > best:
            best_t, best = float(t), f
    return best_t
