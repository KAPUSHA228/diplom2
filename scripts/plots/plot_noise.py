import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

summary_dir = Path("../../experiments_output/summary")
df = pd.read_csv(summary_dir / "noise_control.csv")

# 1. Группируем по датасету, СОХРАНЯЯ шум каждого метода отдельно
grouped = df.groupby("dataset")[["noise_baseline", "noise_smote", "noise_cw", "effect_cw", "effect_smote"]].mean()

# 2. Порядок датасетов для оси X
dataset_order = ["synth_05_r1", "synth_10_r1", "synth_10_r2", "synth_10_r3", "synth_20_r1"]
grouped = grouped.reindex(dataset_order)
labels = ["5% (r1)", "10% (r1)", "10% (r2)", "10% (r3)", "20% (r1)"]

# 3. Средний шум оставляем только для наглядного серого бара на графике 1
grouped["noise_mean"] = grouped[["noise_baseline", "noise_smote", "noise_cw"]].mean(axis=1)

# 4. Отношения считаем на шуме своего метода
grouped["ratio_cw"] = (1 - grouped["effect_cw"]) / (1 - grouped["noise_cw"])
grouped["ratio_smote"] = (1 - grouped["effect_smote"]) / (1 - grouped["noise_smote"])

sns.set_theme(style="whitegrid")
x = range(len(grouped))
width = 0.25

# ==========================================
# ГРАФИК 1: Абсолютные корреляции
# ==========================================
fig1, ax1 = plt.subplots(figsize=(12, 6))

w = 0.18
ax1.bar([i - 2 * w for i in x], grouped["noise_cw"], w, label="Шум CW", color="#d9d9d9", edgecolor="black")
ax1.bar([i - 1 * w for i in x], grouped["effect_cw"], w, label="CW vs base", color="darkorange", edgecolor="black")
ax1.bar([i + 0 * w for i in x], grouped["noise_smote"], w, label="Шум SMOTE", color="#bfbfbf", edgecolor="black")
ax1.bar([i + 1 * w for i in x], grouped["effect_smote"], w, label="SMOTE vs base", color="steelblue", edgecolor="black")

for i, (noise, cw, smote) in enumerate(zip(grouped["noise_mean"], grouped["effect_cw"], grouped["effect_smote"])):
    ax1.text(i - width, noise + 0.01, f"{noise:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax1.text(i, cw + 0.01, f"{cw:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax1.text(i + width, smote + 0.01, f"{smote:.2f}", ha="center", fontsize=9, fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=11)
ax1.set_ylabel("Корреляция Спирмена SHAP-ранжирований", fontsize=12)
ax1.set_title("Абсолютные корреляции (чем ниже, тем сильнее сдвиг)", fontsize=13)
ax1.set_ylim(0.5, 1.05)
ax1.axhline(1.0, color="red", linestyle="--", alpha=0.3, linewidth=1)
ax1.legend(loc="lower right", fontsize=10)

plt.tight_layout()
out_path_1 = summary_dir / "plots" / "noise_control.png"
fig1.savefig(out_path_1, dpi=300)
plt.close(fig1)
print(f"Сохранен: {out_path_1}")

# ==========================================
# ГРАФИК 2: Относительные коэффициенты
# ==========================================
fig2, ax2 = plt.subplots(figsize=(10, 6))

ax2.bar(x, grouped["ratio_cw"], width, label="Class Weight", color="darkorange", edgecolor="black")
ax2.bar([i + width for i in x], grouped["ratio_smote"], width, label="SMOTE", color="steelblue", edgecolor="black")

for i, (ratio_cw, ratio_smote) in enumerate(zip(grouped["ratio_cw"], grouped["ratio_smote"])):
    ax2.text(i, ratio_cw + 0.1, f"{ratio_cw:.1f}", ha="center", fontsize=9, fontweight="bold")
    ax2.text(i + width, ratio_smote + 0.1, f"{ratio_smote:.1f}", ha="center", fontsize=9, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=11)
ax2.set_ylabel("Отношение (1 - корреляция) / (1 - шум метода)", fontsize=12)
ax2.set_title("Во сколько раз сдвиг больше собственного шума метода", fontsize=13)
ax2.axhline(1.0, color="red", linestyle="--", alpha=0.5, linewidth=1, label="Уровень шума")
ax2.legend(fontsize=10)

plt.tight_layout()
out_path_2 = summary_dir / "plots" / "noise_ratios.png"
fig2.savefig(out_path_2, dpi=300)
plt.close(fig2)
print(f"Сохранен: {out_path_2}")

print("\n=== Средние отношения по всем датасетам ===")
print(f"Class Weight: {grouped['ratio_cw'].mean():.2f}x")
print(f"SMOTE:        {grouped['ratio_smote'].mean():.2f}x")
