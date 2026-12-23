"""Обёртки над SHAP и LIME для табличных данных."""

import numpy as np
import shap


def get_shap_values(model, X):
    """
    Возвращает матрицу SHAP-значений (n_samples, n_features) для класса 1.
    Поддерживает tree-модели (RF, XGB) и линейные (LR).
    """
    if hasattr(model, "named_steps"):  # LR в Pipeline
        steps = model.named_steps
        X_scaled = steps["scaler"].transform(X)
        clf = steps["clf"]
        masker = shap.maskers.Independent(X_scaled, max_samples=len(X_scaled))
        explainer = shap.LinearExplainer(clf, masker)
        return np.asarray(explainer.shap_values(X_scaled))

    if hasattr(model, "estimators_"):  # RF
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        return np.asarray(shap_values)[:, :, 1]

    if hasattr(model, "get_booster"):  # XGB
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        return np.asarray(shap_values)

    return None
