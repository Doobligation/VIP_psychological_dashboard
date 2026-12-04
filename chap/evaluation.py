"""Metrics shared by the model calibration scripts, so every model card reports the same things:
confusion matrix, per-class precision / recall / F1, accuracy, macro F1, multiclass Brier score,
expected calibration error, and how true classes spread over the four CHAP risk levels."""
from __future__ import annotations

import numpy as np

from .risk import CLASSES, RISK_NAMES, decision_score, level_from_score


def classification_report(y_true, y_pred, classes=CLASSES) -> dict:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    labels = list(classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": round(float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_class": {c: {"precision": round(float(p), 4), "recall": round(float(r), 4),
                          "f1": round(float(f), 4), "support": int(s)}
                      for c, p, r, f, s in zip(labels, precision, recall, f1, support)},
        "confusion": {"rows": "true", "columns": "predicted", "labels": labels, "matrix": matrix.tolist()},
    }


def calibration_report(y_true, proba, classes=CLASSES, bins=10) -> dict:
    """Brier score (mean over samples of the squared error summed over classes) and the
    top-label expected calibration error."""
    proba = np.asarray(proba, dtype=float)
    onehot = np.array([[1.0 if y == c else 0.0 for c in classes] for y in y_true])
    brier = float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))
    confidence = proba.max(axis=1)
    correct = (np.array(classes)[proba.argmax(axis=1)] == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return {"brier": round(brier, 4), "ece": round(float(ece), 4)}


def risk_level_table(y_true, proba, classes=CLASSES) -> dict:
    """Rows: true class. Columns: CHAP risk level 1..4 (chap.risk.decision_score)."""
    levels = [level_from_score(decision_score(dict(zip(classes, p)))[1]) for p in proba]
    table = {c: {RISK_NAMES[l]: 0 for l in RISK_NAMES} for c in classes}
    for y, level in zip(y_true, levels):
        table[y][RISK_NAMES[level]] += 1
    return {"rows": "true class", "columns": "CHAP risk level", "table": table}


def full_report(y_true, proba, classes=CLASSES) -> dict:
    proba = np.asarray(proba, dtype=float)
    pred = np.array(classes)[proba.argmax(axis=1)]
    return {**classification_report(y_true, pred, classes),
            "calibration": calibration_report(y_true, proba, classes),
            "risk_levels": risk_level_table(y_true, proba, classes)}
