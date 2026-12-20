"""Метрики качества, устойчивые к дисбалансу классов."""

import numpy as np
from sklearn.metrics import (
    f1_score,
    fbeta_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix,
)


def geometric_mean(y_true, y_pred):
    """Среднее геометрическое чувствительности и специфичности (G-Mean)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return float(np.sqrt(sensitivity * specificity))


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """
    Основные метрики для задачи с дисбалансом.
    PR-AUC — первичная метрика (устойчива к сильному дисбалансу).
    Args:
        y_true: истинные метки
        y_pred: предсказанные метки
        y_proba: вероятности положительного класса (для PR-AUC)
    Returns:
        dict: {'f1', 'f2', 'precision', 'recall', 'g_mean', 'mcc', 'pr-auc', 'roc-auc'}
    """
    metrics = {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "g_mean": geometric_mean(y_true, y_pred),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    if y_proba is not None:
        metrics["pr_auc"] = float(average_precision_score(y_true, y_proba))
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics
