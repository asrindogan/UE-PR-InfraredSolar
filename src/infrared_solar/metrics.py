"""Evaluation metrics.

All metrics are computed from the true labels and the predicted class
probabilities of the test set, so they can be recomputed later from the
saved ``predictions.npz`` without re-running the model.

Definitions used in the proposal:

* macro F1 / precision / recall: unweighted mean over the 12 classes, so a
  rare class counts as much as No-Anomaly.
* per-fault recall: recall of each anomaly class (RQ2).
* false-alarm rate (FAR): share of truly normal (No-Anomaly) modules that are
  predicted as *any* fault:   FAR = FP_normal / (FP_normal + TN_normal)   (RQ3)
* miss rate: share of truly faulty modules that are predicted as
  No-Anomaly:                 miss = FN_fault / (FN_fault + TP_fault)
* ROC-AUC: one-vs-rest, macro-averaged over classes.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)

from . import config as C


def false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray, normal: int = C.NORMAL_INDEX) -> float:
    normal_mask = y_true == normal
    if not normal_mask.any():
        return float("nan")
    return float((y_pred[normal_mask] != normal).mean())


def miss_rate(y_true: np.ndarray, y_pred: np.ndarray, normal: int = C.NORMAL_INDEX) -> float:
    fault_mask = y_true != normal
    if not fault_mask.any():
        return float("nan")
    return float((y_pred[fault_mask] == normal).mean())


def far_vs_threshold(y_true: np.ndarray, probs: np.ndarray, thresholds=None,
                     normal: int = C.NORMAL_INDEX):
    """Binary normal/faulty decision: a module is flagged as faulty when
    ``P(fault) = 1 - P(No-Anomaly) >= t``. Returns thresholds, FAR and miss
    rate for every threshold."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    p_fault = 1.0 - probs[:, normal]
    is_normal = y_true == normal
    far = np.array([(p_fault[is_normal] >= t).mean() for t in thresholds])
    miss = np.array([(p_fault[~is_normal] < t).mean() for t in thresholds])
    return np.asarray(thresholds), far, miss


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """All scalar and per-class metrics for one model on one data split."""
    y_pred = probs.argmax(axis=1)
    labels = list(range(C.NUM_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)

    present = np.unique(y_true)
    try:
        # One-vs-rest AUC; only defined for classes present in y_true.
        auc = roc_auc_score(y_true, probs[:, present] / probs[:, present].sum(1, keepdims=True),
                            multi_class="ovr", average="macro", labels=present) \
            if len(present) > 2 else float("nan")
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_roc_auc": float(auc),
        "false_alarm_rate": false_alarm_rate(y_true, y_pred),
        "miss_rate": miss_rate(y_true, y_pred),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, name in enumerate(C.CLASS_NAMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def report_text(y_true: np.ndarray, probs: np.ndarray) -> str:
    """scikit-learn classification report (precision/recall/F1 per class)."""
    return classification_report(y_true, probs.argmax(1), labels=list(range(C.NUM_CLASSES)),
                                 target_names=C.CLASS_NAMES, digits=3, zero_division=0)


def binary_confusion(y_true: np.ndarray, y_pred: np.ndarray, normal: int = C.NORMAL_INDEX) -> np.ndarray:
    """2x2 confusion matrix, rows/cols = [Normal, Faulty]."""
    t = (y_true != normal).astype(int)
    p = (y_pred != normal).astype(int)
    return confusion_matrix(t, p, labels=[0, 1])
