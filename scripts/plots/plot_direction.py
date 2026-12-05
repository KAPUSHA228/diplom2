import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Загрузка данных
summary_dir = Path("../../experiments_output/summary")
df = pd.read_csv(summary_dir / "per_split_metrics.csv")
df = df[df["dataset"].str.match(r"^synth_\d+_r\d$")]

# 2. Усредняем по разбиениям для каждого набора
grouped = df.groupby(["dataset", "model", "balancer"])["sign_agreement"].mean().reset_index()

# Извлекаем долю (1, 5, 10, 20, 30) в отдельную колонку
grouped["ratio"] = grouped["dataset"].str.extract(r"synth_(\d+)_")[0].astype(int)

# 3. Настройка графиков
sns.set_theme(style="whitegrid")
ratios = [1, 5, 10, 20, 30]
models = ["LR", "RF", "XGB"]

# Создаем 3 графика подряд (1 строка, 3 колонки)
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for ax, model in zip(axes, models):
    # Берем данные только для текущей модели и нужных методов
    sub = grouped[(grouped["model"] == model) & (grouped["balancer"].isin(["smote", "class_weight"]))]

    # Рисуем SMOTE (пунктир) и Class Weight (сплошная)
    for bal, label, style, color, marker in [
        ("smote", "SMOTE", "--", "tab:blue", "o"),
        ("class_weight", "Class Weight", "-", "tab:orange", "s"),
    ]:
        bal_data = sub[sub["balancer"] == bal]
        # Считаем среднее по генерациям для каждой доли
        means = [bal_data[bal_data["ratio"] == r]["sign_agreement"].mean() for r in ratios]

        ax.plot(ratios, means, marker=marker, linestyle=style, label=label, color=color)

    # Оформление каждого подграфика
    ax.set_title(f"Модель: {model}")
    ax.set_xlabel("Доля миноритарного класса (%)")
    if ax == axes[0]:
        ax.set_ylabel("Доля совпавших знаков")

    ax.set_ylim(0.4, 1.05)  # Единый масштаб по Y
    ax.legend()

# Общий заголовок
plt.suptitle("Совпадение знаков SHAP с базовой моделью (Direction Fidelity)", fontsize=14)
plt.tight_layout()

# 4. Сохранение
out_path = summary_dir / "plots" / "direction_fidelity.png"
plt.savefig(out_path, dpi=300)
plt.close()
print(f"График сохранен: {out_path}")
