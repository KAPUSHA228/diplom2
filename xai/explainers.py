"""Обёртки над SHAP и LIME для табличных данных."""

import numpy as np
import shap


def get_shap_values(model, X):
    """
    Возвращает матрицу SHAP-значений (n_samples, n_features) для класса 1.
    Поддерживает tree-модели (RF, XGB) и линейные (LR).
    """
    if hasattr(model, "named_steps"):
        steps = model.named_steps
        if "scaler" in steps and "clf" in steps:
            X_scaled = steps["scaler"].transform(X)
            clf = steps["clf"]
            masker = shap.maskers.Independent(X_scaled, max_samples=len(X_scaled))
            explainer = shap.LinearExplainer(clf, masker)
            shap_values = explainer.shap_values(X_scaled)
            return np.asarray(shap_values)
        model = steps.get("clf", model)

    if hasattr(model, "get_booster") or hasattr(model, "estimators_"):
        # Для деревьев (RF, XGB) фоновый датасет не нужен, они работают по структуре
        explainer = shap.TreeExplainer(model)
    elif hasattr(model, "coef_"):
        # Для линейных моделей указываем, что можно использовать все объекты
        explainer = shap.LinearExplainer(model, X, feature_perturbation="interventional", n_jobs=1)
    else:
        # Для всех остальных (на всякий случай) — явно задаем max_samples
        explainer = shap.Explainer(model, X, max_samples=len(X), n_jobs=1)

    shap_values = explainer.shap_values(X)

    # Приводим к одному массиву (класс 1)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]
    elif hasattr(shap_values, "values"):
        shap_values = shap_values.values
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1] if shap_values.shape[2] > 1 else shap_values[:, :, 0]
    return np.asarray(shap_values)
