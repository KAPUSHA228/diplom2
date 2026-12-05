import pandas as pd
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed
from pathlib import Path

from balancing.registry import BALANCERS
from experiments.runner import _load_dataset, _fit_model
from ml_core.models.registry import get_model
from xai.explainers import get_shap_values
from xai.stability import rank_correlation


def shap_for(X_tr, y_tr, X_te, bal, seed):
    """Обучает модель с заданным балансировщиком и сидом, возвращает SHAP."""
    cls = BALANCERS[bal]
    b = cls(random_state=seed) if bal == "smote" else cls()
    Xr, yr = b.fit_resample(X_tr, y_tr)
    sw = b.get_sample_weight(yr) if bal == "class_weight" else None
    m = get_model("RF")
    m.set_params(random_state=seed)
    return get_shap_values(_fit_model(m, Xr, yr, sw), X_te)


def _process_fold(ds, rep, fold_idx, tr, te):
    """Обрабатывает один фолд: обучает 6 моделей, возвращает корреляции."""
    X, y = _load_dataset(ds)
    Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], y.iloc[tr]

    # Генерируем SHAP для всех комбинаций (метод × сид)
    S = {(b, s): shap_for(Xtr, ytr, Xte, b, s) for b in ["baseline", "smote", "class_weight"] for s in (42, 43)}

    return {
        "dataset": ds,
        "repeat": rep,
        "fold": fold_idx,
        "noise_baseline": rank_correlation(S["baseline", 42], S["baseline", 43]),
        "noise_smote": rank_correlation(S["smote", 42], S["smote", 43]),
        "noise_cw": rank_correlation(S["class_weight", 42], S["class_weight", 43]),
        "effect_smote": rank_correlation(S["baseline", 42], S["smote", 42]),
        "effect_cw": rank_correlation(S["baseline", 42], S["class_weight", 42]),
    }


if __name__ == "__main__":
    datasets = ["synth_05_r1", "synth_10_r1", "synth_10_r2", "synth_10_r3", "synth_20_r1"]
    tasks = []

    # Формируем список задач (датасет, повтор, фолд, индексы)
    for ds in datasets:
        X, y = _load_dataset(ds)  # загружаем один раз, чтобы получить индексы
        for rep in range(3):
            skf = StratifiedKFold(5, shuffle=True, random_state=42 + rep)
            for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
                tasks.append((ds, rep, fold_idx, tr, te))

    print(f"Запуск {len(tasks)} задач с параллелизмом (n_jobs=-1)...")

    results = Parallel(n_jobs=-1, verbose=10)(
        delayed(_process_fold)(ds, rep, fold_idx, tr, te) for ds, rep, fold_idx, tr, te in tasks
    )

    df = pd.DataFrame(results)
    print(df.groupby("dataset").mean().round(3))

    out_path = Path("../../experiments_output/summary/noise_control.csv")
    df.to_csv(out_path, index=False)
    print(f"Сохранено в {out_path}")
