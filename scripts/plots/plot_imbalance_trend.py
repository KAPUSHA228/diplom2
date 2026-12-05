import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

summary_dir = Path("../../experiments_output/summary")
df = pd.read_csv(summary_dir / "per_split_metrics.csv")
df = df[df["dataset"].str.match(r"^synth_\d+_r\d$")]

# Усредняем по разбиениям для каждого набора
grouped = df.groupby(["dataset", "model", "balancer"])[["spearman", "signal5"]].mean().reset_index()

# Добавляем колонку с долей (1, 5, 10, 20, 30)
grouped["ratio"] = grouped["dataset"].str.extract(r"synth_(\d+)_")[0].astype(int)

sns.set_theme(style="whitegrid")
ratios = [1, 5, 10, 20, 30]
models = ["LR", "RF", "XGB"]

# --- ГРАФИК 1: Корреляция Спирмена ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
for ax, model in zip(axes, models):
    sub = grouped[(grouped["model"] == model) & (grouped["balancer"].isin(["smote", "class_weight"]))]
    for bal, style in [("smote", "--"), ("class_weight", "-")]:
        bal_data = sub[sub["balancer"] == bal]
        means = [bal_data[bal_data["ratio"] == r]["spearman"].mean() for r in ratios]
        ax.plot(ratios, means, marker="o", linestyle=style, label=bal)

    ax.set_title(f"Модель: {model}")
    ax.set_xlabel("Доля миноритарного класса (%)")
    if ax == axes[0]:
        ax.set_ylabel("Корреляция с baseline")
    ax.set_ylim(0, 1.05)
    ax.legend()

plt.suptitle("Стабильность ранжирования (Корреляция Спирмена)")
plt.tight_layout()
plt.savefig(summary_dir / "plots" / "spearman_by_model.png", dpi=300)
plt.close()

# --- ГРАФИК 2: Истинные признаки (Top-5) ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
for ax, model in zip(axes, models):
    sub = grouped[(grouped["model"] == model) & (grouped["balancer"].isin(["smote", "class_weight"]))]
    for bal, style in [("smote", "--"), ("class_weight", "-")]:
        bal_data = sub[sub["balancer"] == bal]
        means = [bal_data[bal_data["ratio"] == r]["signal5"].mean() for r in ratios]
        ax.plot(ratios, means, marker="o", linestyle=style, label=bal)

    ax.set_title(f"Модель: {model}")
    ax.set_xlabel("Доля миноритарного класса (%)")
    if ax == axes[0]:
        ax.set_ylabel("Доля истинных признаков в Топ-5")
    ax.set_ylim(0.4, 1.05)
    ax.legend()

plt.suptitle("Восстановление истинных признаков (Top-5)")
plt.tight_layout()
plt.savefig(summary_dir / "plots" / "truth_by_model.png", dpi=300)
plt.close()
print("Сохранены графики: spearman_by_model.png, truth_by_model.png")
