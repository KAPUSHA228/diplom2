"""Проверка метрик стабильности SHAP-объяснений."""

import numpy as np
import pytest

from xai.explainers import get_shap_values
from xai.stability import (
    feature_importance,
    rank_correlation,
    top_k_overlap,
)


def test_shap_shape(trained_rf):
    """SHAP-значения имеют форму (n_samples, n_features)."""
    model, X = trained_rf
    shap_vals = get_shap_values(model, X)
    assert shap_vals.shape == (len(X), X.shape[1])


def test_rank_correlation_identical_is_one(trained_rf):
    """Корреляция Спирмена объяснения с самим собой = 1."""
    model, X = trained_rf
    shap_vals = get_shap_values(model, X)
    corr = rank_correlation(shap_vals, shap_vals)
    assert corr == pytest.approx(1.0, abs=1e-9)


def test_rank_correlation_range(trained_rf):
    """Корреляция Спирмена лежит в [-1, 1]."""
    model, X = trained_rf
    shap_1 = get_shap_values(model, X)
    rng = np.random.default_rng(0)
    shap_2 = shap_1 + rng.normal(0, 0.1, size=shap_1.shape)
    corr = rank_correlation(shap_1, shap_2)
    assert -1.0 <= corr <= 1.0


def test_top_k_overlap_identical_is_one(trained_rf):
    """Доля совпадений топ-K с самим собой = 1."""
    model, X = trained_rf
    shap_vals = get_shap_values(model, X)
    overlap = top_k_overlap(shap_vals, shap_vals, k=3)
    assert overlap == pytest.approx(1.0)


def test_top_k_overlap_range(trained_rf):
    """Доля совпадений топ-K лежит в [0, 1]."""
    model, X = trained_rf
    shap_1 = get_shap_values(model, X)
    rng = np.random.default_rng(1)
    shap_2 = rng.normal(0, 1, size=shap_1.shape)
    overlap = top_k_overlap(shap_1, shap_2, k=3)
    assert 0.0 <= overlap <= 1.0


def test_feature_importance_shape(trained_rf):
    """Важность признака — вектор длины n_features, неотрицательный."""
    model, X = trained_rf
    shap_vals = get_shap_values(model, X)
    imp = feature_importance(shap_vals)
    assert imp.shape == (X.shape[1],)
    assert np.all(imp >= 0)
