"""Metrics for quality inspection, where missing a defect costs more than a false alarm."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_for_recall(y_true, probabilities, target_recall: float = 0.95) -> float:
    """Highest threshold that still catches at least `target_recall` of defects."""
    precision, recall, thresholds = precision_recall_curve(np.asarray(y_true), np.asarray(probabilities))
    ok = np.where(recall[:-1] >= target_recall)[0]
    return float(thresholds[ok[-1]]) if len(ok) else 0.5


def classification_metrics(y_true, probabilities, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities)
    y_pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "defect_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "defect_precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4) if both else None,
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4) if both else None,
        "accuracy": round(float((y_pred == y_true).mean()), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": round(float(threshold), 4),
        "images": int(len(y_true)),
    }
