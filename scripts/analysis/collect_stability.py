"""
Сборка полных матриц стабильности по всем комбинациям.
Учитывает повторы (n_repeats) и считает корреляцию поблочно.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from xai import rank_correlation, top_k_overlap

runs_dir = Path("../../experiments_output/runs")
out_dir = Path("../../experiments_output/summary/stability")
out_dir.mkdir(parents=True, exist_ok=True)

# Словарь для сбора данных: (датасет, модель) -> {метод: {блок: важность}}
collected_data = {}

for run_dir in runs_dir.iterdir():
    if not run_dir.is_dir():
        continue

    config_path = run_dir / "config.json"
    shap_path = run_dir / "shap_values.npy"

    if not config_path.exists() or not shap_path.exists():
        continue

    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)

    ds_name = cfg["dataset"]
    model_name = cfg["model"]
    bal_name = cfg["balancer"]

    # Загружаем 3D-массив (25 блоков, N_тест, 20 признаков)
    shap_3d = np.load(shap_path)

    # Считаем важность признаков для каждого блока отдельно
    # np.abs(shap_3d) -> модуль, .mean(axis=1) -> усреднение по тестовым объектам
    # Получаем матрицу (25, 20)
    importance_matrix = np.abs(shap_3d).mean(axis=1)

    key = (ds_name, model_name)
    if key not in collected_data:
        collected_data[key] = {}
    if bal_name not in collected_data[key]:
        collected_data[key][bal_name] = {}

    # Сохраняем важности по блокам (индекс блока = fold + repeat * cv_folds)
    for i in range(importance_matrix.shape[0]):
        collected_data[key][bal_name][i] = importance_matrix[i]

# Теперь считаем матрицы стабильности
for (ds_name, model_name), balancers_raw in collected_data.items():
    balancers = list(balancers_raw.keys())
    n = len(balancers)

    # Инициализируем матрицы корреляций и top-k
    corr_matrix = np.zeros((n, n))
    overlap_matrix = np.zeros((n, n))

    for i, bal_a in enumerate(balancers):
        for j, bal_b in enumerate(balancers):
            if i == j:
                corr_matrix[i, j] = 1.0
                overlap_matrix[i, j] = 1.0
                continue

            # Считаем корреляцию для каждого из 25 блоков
            blocks_a = balancers_raw[bal_a]
            blocks_b = balancers_raw[bal_b]
            block_corrs = []
            block_overlaps = []

            for block_idx in blocks_a:
                raw_a = blocks_a[block_idx]
                raw_b = blocks_b[block_idx]

                # Корреляция Спирмена
                block_corrs.append(rank_correlation(raw_a, raw_b))

                # Top-K (например, K=5)
                block_overlaps.append(top_k_overlap(raw_a, raw_b, k=5))

            # Усредняем по 25 блокам
            corr_matrix[i, j] = np.mean(block_corrs)
            overlap_matrix[i, j] = np.mean(block_overlaps)

    # Сохраняем в CSV
    prefix = f"{ds_name}_{model_name}"
    pd.DataFrame(corr_matrix, index=balancers, columns=balancers).to_csv(out_dir / f"stability_corr_{prefix}.csv")
    pd.DataFrame(overlap_matrix, index=balancers, columns=balancers).to_csv(out_dir / f"stability_overlap_{prefix}.csv")
    print(f"[OK] Собраны матрицы для {prefix}")

print("\nГотово. Матрицы в experiments_output/summary/stability")
