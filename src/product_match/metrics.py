"""Validation-only operating points and tie-correct matching metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def validate_arrays(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or not len(y):
        raise ValueError("Labels and scores must be equally sized, nonempty 1-D arrays")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Labels must be binary and scores finite")
    return y.astype(int), s


def choose_threshold(labels, scores, min_precision: float | None = None) -> dict:
    """Maximise validation F1, or validation recall subject to a precision target."""
    y, s = validate_arrays(labels, scores)
    if set(y) != {0, 1}:
        raise ValueError("Threshold selection requires both classes")
    if min_precision is not None and not 0 < min_precision <= 1:
        raise ValueError("min_precision must be in (0, 1]")
    precision, recall, thresholds = precision_recall_curve(y, s)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    if min_precision is None:
        # Higher threshold resolves equal objectives conservatively.
        best = max(range(len(thresholds)), key=lambda i: (f1[i], precision[i], thresholds[i]))
        objective = "validation_f1"
    else:
        eligible = np.flatnonzero(precision >= min_precision)
        if not len(eligible):
            return {
                "threshold": float(np.nextafter(s.max(), np.inf)),
                "objective": "validation_recall_at_precision",
                "target_met": False,
                "min_precision": min_precision,
            }
        best = max(eligible, key=lambda i: (recall[i], precision[i], thresholds[i]))
        objective = "validation_recall_at_precision"
    return {
        "threshold": float(thresholds[best]),
        "objective": objective,
        "target_met": True,
        "min_precision": min_precision,
    }


def classification_metrics(labels, scores, threshold: float) -> dict:
    y, s = validate_arrays(labels, scores)
    pred = s >= threshold
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "accuracy": (tp + tn) / len(y),
        "average_precision": float(average_precision_score(y, s)) if y.sum() else None,
        "roc_auc": float(roc_auc_score(y, s)) if len(set(y)) == 2 else None,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
