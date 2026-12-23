import json
import numpy as np
import pandas as pd
from pathlib import Path
from xai import rank_correlation, top_k_overlap

runs = Path("../../experiments_output/runs")
data = {}
raw_shap = {}

for d in runs.iterdir():
    c, s = d / "config.json", d / "shap_values.npy"
    if not (c.exists() and s.exists()):
        continue
    cfg = json.load(open(c, encoding="utf-8"))
    shap_3d = np.load(s)
    raw_shap[(cfg["dataset"], cfg["model"], cfg["balancer"])] = shap_3d
    data[(cfg["dataset"], cfg["model"], cfg["balancer"])] = np.abs(shap_3d).mean(axis=1)  # (15, n_features)

rows = []
for (ds, m, b), imp in data.items():
    base_imp = data.get((ds, m, "baseline"))
    base_raw = raw_shap.get((ds, m, "baseline"))
    if base_imp is None or base_raw is None:
        continue

    synth = ds.startswith("synth_")

    for i in range(imp.shape[0]):
        v = imp[i]
        base_v = base_imp[i]

        target_raw = raw_shap[(ds, m, b)][i]
        base_raw_i = base_raw[i]
        spearman = rank_correlation(target_raw, base_raw_i)
        overlap = top_k_overlap(target_raw, base_raw_i, k=5)
        top5 = set(np.argsort(-v)[:5])

        # sign_agreement считаем только по первым 7 признакам для синтетики
        if synth:
            # Берем только первые 7 признаков (сигнал)
            b_7 = base_raw_i[:7]
            t_7 = target_raw[:7]
            # Маска: где хотя бы один из методов дал ненулевой SHAP
            mask = (b_7 != 0) | (t_7 != 0)
            if mask.sum() > 0:
                sign_agreement = np.mean(np.sign(b_7[mask]) == np.sign(t_7[mask]))
            else:
                sign_agreement = np.nan
        else:
            mask = (base_raw_i != 0) | (target_raw != 0)
            if mask.sum() > 0:
                sign_agreement = np.mean(np.sign(base_raw_i[mask]) == np.sign(target_raw[mask]))
            else:
                sign_agreement = np.nan

        # Метрики истины только для синтетики
        is_true_synth = synth and (ds != "synth_lr_test")

        rows.append(
            dict(
                dataset=ds,
                model=m,
                balancer=b,
                split=i,
                spearman=spearman,
                overlap5=overlap,
                sign_agreement=sign_agreement,
                info5=len(top5 & set(range(5))) / 5 if is_true_synth else np.nan,
                signal5=len(top5 & set(range(7))) / 5 if is_true_synth else np.nan,
                mass7=v[:7].sum() / v.sum() if is_true_synth else np.nan,
            )
        )
pd.DataFrame(rows).to_csv("../../experiments_output/summary/per_split_metrics.csv", index=False)
print("Сохранено в per_split_metrics.csv")
