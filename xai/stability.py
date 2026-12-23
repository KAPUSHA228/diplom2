"""
Метрики стабильности SHAP-объяснений при смене метода балансировки.
Ранговая корреляция Спирмена, доля совпадений в топ-K, бутстрэп-дисперсия.
"""

import numpy as np
from scipy.stats import spearmanr


def feature_importance(shap_values: np.ndarray) -> np.ndarray:
    """Глобальная важность признака = среднее |SHAP| по наблюдениям."""
    return np.abs(shap_values).mean(axis=0)


def rank_correlation(shap_1: np.ndarray, shap_2: np.ndarray) -> float:
    """
    Ранговая корреляция Спирмена между важностями признаков двух балансировщиков.
    Возвращает значение в [-1, 1]; 1 — идеальное совпадение ранжирований.
    """
    imp_1 = feature_importance(shap_1)
    imp_2 = feature_importance(shap_2)
    if np.allclose(imp_1, imp_1[0]) or np.allclose(imp_2, imp_2[0]):
        return 0.0
    corr, _ = spearmanr(imp_1, imp_2)
    return float(corr) if not np.isnan(corr) else 0.0


def top_k_overlap(shap_1: np.ndarray, shap_2: np.ndarray, k: int = 5) -> float:
    """
    Доля совпавших признаков в топ-K по важности.
    Возвращает значение в [0, 1]; 1 — топ-K полностью совпал.
    """
    imp_1 = feature_importance(shap_1)
    imp_2 = feature_importance(shap_2)
    top_1 = set(np.argsort(-imp_1)[:k])
    top_2 = set(np.argsort(-imp_2)[:k])
    return len(top_1 & top_2) / k
