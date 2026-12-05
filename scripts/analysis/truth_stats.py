import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

df = pd.read_csv("../../experiments_output/summary/per_split_metrics.csv")
df = df[df["dataset"].str.match(r"^synth_\d+_r\d$")]

metrics = ["info5", "signal5", "mass7"]
stats_rows = []

for model in ["LR", "RF", "XGB"]:
    sub = df[(df["model"] == model) & (df["balancer"].isin(["smote", "baseline"]))]

    for metric in metrics:
        grouped = sub.groupby(["dataset", "balancer"])[metric].mean().unstack()

        if "smote" in grouped.columns and "baseline" in grouped.columns:
            delta = grouped["smote"] - grouped["baseline"]
            stat, p = wilcoxon(grouped["smote"], grouped["baseline"])

            stats_rows.append({"model": model, "metric": metric, "mean_delta": delta.mean(), "p_value": p})

df_stats = pd.DataFrame(stats_rows)
# Применяем Холм отдельно для каждой метрики (3 модели × 1 сравнение = 3 теста)
df_stats["p_holm"] = df_stats.groupby("metric")["p_value"].transform(lambda x: multipletests(x, method="holm")[1])

print("\n=== СТАТИСТИКА ПО ИСТИННЫМ ПРИЗНАКАМ (SMOTE vs Baseline) ===")
print(df_stats.to_string(index=False))
