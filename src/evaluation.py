"""Evaluation metrics implemented from scratch."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, positive: int = 1) -> dict[str, int]:
    """Return binary confusion matrix counts."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == positive) & (y_pred == positive)))
    tn = int(np.sum((y_true != positive) & (y_pred != positive)))
    fp = int(np.sum((y_true != positive) & (y_pred == positive)))
    fn = int(np.sum((y_true == positive) & (y_pred != positive)))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision(y_true, y_pred, positive: int = 1) -> float:
    cm = confusion_matrix(y_true, y_pred, positive)
    denominator = cm["TP"] + cm["FP"]
    return cm["TP"] / denominator if denominator else 0.0


def recall(y_true, y_pred, positive: int = 1) -> float:
    cm = confusion_matrix(y_true, y_pred, positive)
    denominator = cm["TP"] + cm["FN"]
    return cm["TP"] / denominator if denominator else 0.0


def f1_score(y_true, y_pred, positive: int = 1) -> float:
    p = precision(y_true, y_pred, positive)
    r = recall(y_true, y_pred, positive)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def classification_report(y_true, y_pred, positive: int = 1) -> dict[str, float | dict[str, int]]:
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred, positive),
        "recall": recall(y_true, y_pred, positive),
        "f1_score": f1_score(y_true, y_pred, positive),
        "confusion_matrix": confusion_matrix(y_true, y_pred, positive),
    }

