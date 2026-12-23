import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from ml_core.models.registry import MODEL_REGISTRY

df = pd.read_csv("../../experiments_output/summary/per_split_metrics.csv")
df = df[df["dataset"].str.match(r"^synth_\d+_r\d$")]

metrics = ["info5", "signal5", "mass7"]
stats_rows = []

for model in MODEL_REGISTRY:
    sub = df[(df["model"] == model) & (df["balancer"].isin(["smote", "class_weight", "baseline"]))]

    for metric in metrics:
        grouped = sub.groupby(["dataset", "balancer"])[metric].mean().unstack()

        if "baseline" in grouped.columns:
            for method in ["smote", "class_weight"]:
                if method in grouped.columns:
                    delta = grouped[method] - grouped["baseline"]
                    _, p = wilcoxon(grouped[method], grouped["baseline"])

                    stats_rows.append(
                        {"model": model, "metric": metric, "method": method, "mean_delta": delta.mean(), "p_value": p}
                    )

df_stats = pd.DataFrame(stats_rows)
# Применяем Холм отдельно для каждой метрики (3 модели × 1 сравнение = 3 теста)
df_stats["p_holm"] = multipletests(df_stats["p_value"], method="holm")[1]
print("\n=== СТАТИСТИКА ПО ИСТИННЫМ ПРИЗНАКАМ (SMOTE vs Baseline) ===")
print(df_stats.to_string(index=False))
