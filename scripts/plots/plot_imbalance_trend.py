from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

summary_dir = Path("../../experiments_output/summary")

# 1. Загружаем готовые метрики (рассчитанные в per_split_metrics.py)
df = pd.read_csv(summary_dir / "per_split_metrics.csv")

# 2. Оставляем только синтетику (15 наборов)
df = df[df["dataset"].str.match(r"^synth_\d+_r\d$")]

# 3. Извлекаем долю дисбаланса (1, 5, 10, 20, 30) из имени датасета
df["ratio"] = df["dataset"].str.extract(r"synth_(\d+)_")[0].astype(int)

# 4. Оставляем только SMOTE и Class Weight
df = df[df["balancer"].isin(["smote", "class_weight"])]
df["Method"] = df["balancer"].map({"smote": "SMOTE", "class_weight": "Class Weight"})

# 5. Усредняем по 15 разбиениям и 3 генерациям для каждой доли
grouped = df.groupby(["model", "ratio", "Method"])[["spearman", "signal5"]].mean().reset_index()

# --- Построение графиков ---
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ratios = [1, 5, 10, 20, 30]

# График 1: Корреляция Спирмена
ax = axes[0]
for model, color in zip(["LR", "RF", "XGB"], ["blue", "green", "red"]):
    sub = grouped[grouped["model"] == model]

    # Извлекаем значения для SMOTE и Class Weight, выстраиваем по порядку долей
    smote_means = sub[sub["Method"] == "SMOTE"].set_index("ratio")["spearman"].reindex(ratios).values
    cw_means = sub[sub["Method"] == "Class Weight"].set_index("ratio")["spearman"].reindex(ratios).values

    ax.plot(ratios, smote_means, marker="o", linestyle="--", color=color, alpha=0.6, label=f"SMOTE ({model})")
    ax.plot(ratios, cw_means, marker="s", linestyle="-", color=color, label=f"Class Weight ({model})")

ax.set_title("Стабильность ранжирования (Корреляция Спирмена)")
ax.set_xlabel("Доля миноритарного класса (%)")
ax.set_ylabel("Корреляция с baseline")
ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

# График 2: Истина (signal5)
ax = axes[1]
for model, color in zip(["LR", "RF", "XGB"], ["blue", "green", "red"]):
    sub = grouped[grouped["model"] == model]

    smote_means = sub[sub["Method"] == "SMOTE"].set_index("ratio")["signal5"].reindex(ratios).values
    cw_means = sub[sub["Method"] == "Class Weight"].set_index("ratio")["signal5"].reindex(ratios).values

    ax.plot(ratios, smote_means, marker="o", linestyle="--", color=color, alpha=0.6, label=f"SMOTE ({model})")
    ax.plot(ratios, cw_means, marker="s", linestyle="-", color=color, label=f"Class Weight ({model})")

ax.set_title("Восстановление истинных признаков (Доля в Топ-5)")
ax.set_xlabel("Доля миноритарного класса (%)")
ax.set_ylabel("Доля истинных признаков в Топ-5")
ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

plt.tight_layout()
plt.savefig(summary_dir / "final_pipeline_analysis.png", dpi=300)
print("График сохранен: final_pipeline_analysis.png")
