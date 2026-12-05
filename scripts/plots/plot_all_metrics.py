import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Загрузка данных
summary_dir = Path("../../experiments_output/summary")
df = pd.read_csv(summary_dir / "all_metrics.csv")
df = df[df["dataset"].str.match(r"^synth_\d+_r\d$")]

# 2. Усредняем по 15 (или 25) разбиениям для каждого набора
grouped = df.groupby(["dataset", "model", "balancer"])[["pr_auc", "mcc", "f2", "g_mean"]].mean().reset_index()

# 3. Считаем разницу с baseline
baseline = grouped[grouped["balancer"] == "baseline"].set_index(["dataset", "model"])[["pr_auc", "mcc", "f2", "g_mean"]]
baseline.columns = [f"{c}_baseline" for c in baseline.columns]
grouped = grouped.join(baseline, on=["dataset", "model"])

for metric in ["pr_auc", "mcc", "f2", "g_mean"]:
    grouped[f"{metric}_delta"] = grouped[metric] - grouped[f"{metric}_baseline"]

# 4. Оставляем ВСЕ методы КРОМЕ baseline (его дельта всегда 0, он не нужен на графике)
methods_to_plot = ["class_weight", "smote", "borderline_smote", "adasyn", "smote_tomek", "smote_enn"]
grouped = grouped[grouped["balancer"].isin(methods_to_plot)]

# 5. Готовим данные для seaborn (среднее по всем датасетам для каждой комбинации модель+метод)
plot_data = []
for metric in ["pr_auc", "mcc", "f2", "g_mean"]:
    for model in ["LR", "RF", "XGB"]:
        for method in methods_to_plot:
            mean_delta = grouped[(grouped["model"] == model) & (grouped["balancer"] == method)][
                f"{metric}_delta"
            ].mean()
            plot_data.append({"Metric": metric, "Model": model, "Method": method, "Delta": mean_delta})

plot_df = pd.DataFrame(plot_data)

# 6. Строим и сохраняем отдельный график для каждой метрики
sns.set_theme(style="whitegrid")
for metric in ["pr_auc", "mcc", "f2", "g_mean"]:
    plt.figure(figsize=(12, 6))  # Сделали чуть шире из-за длинных названий методов
    sub = plot_df[plot_df["Metric"] == metric]

    # ИЗМЕНЕНИЕ: по оси X - Методы, в легенде (hue) - Модели
    ax = sns.barplot(data=sub, x="Method", y="Delta", hue="Model", palette="viridis")

    plt.axhline(0, color="black", linewidth=1.5, linestyle="--")
    plt.title(f"Изменение {metric.upper()} относительно baseline (среднее по наборам)")
    plt.ylabel("Разница (Метод - Baseline)")
    plt.xlabel("Метод балансировки")

    # Поворачиваем подписи по оси X, чтобы длинные названия не наезжали друг на друга
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="Модель", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    out_path = summary_dir / "plots" / f"metric_{metric}_bars.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Сохранен график: {out_path}")
