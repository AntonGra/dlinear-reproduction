"""Rebuild the ETTh1 window comparison and learning curves from saved runs."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
CONFIG = ["model", "history", "horizon"]
KEY = CONFIG + ["seed"]
MODELS = {"DLinear": "#067367", "FEDformer": "#315baa", "Autoformer": "#b14e23"}
COLORS = {2021: "#165a9e", 2022: "#af461d", 2023: "#188371"}


def window_table(runs):
    rows = runs[runs.horizon.isin([96, 720])]
    expected = pd.MultiIndex.from_product(
        [list(MODELS), [96, 192, 336, 720], [96, 720], list(COLORS)], names=KEY
    )
    if not rows.set_index(KEY).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Check all 72 model, history, horizon and seed combinations")
    if rows[["mse", "mae"]].isna().any().any():
        raise ValueError("Missing full-test metrics")
    return rows.groupby(CONFIG).agg(
        mse=("mse", "mean"), mse_sd=("mse", "std"),
        mae=("mae", "mean"), mae_sd=("mae", "std"),
        part=("part", "first"), device=("device", lambda x: " + ".join(x.unique())),
        seconds=("seconds", "mean"),
    ).reset_index()


def compare_windows(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    for ax, horizon in zip(axes, [96, 720]):
        for model, color in MODELS.items():
            df = table[(table.horizon == horizon) & (table.model == model)]
            ax.errorbar(df.history, df.mse, yerr=df.mse_sd, capsize=4, color=color,
                        marker="o", linewidth=2, label=model)
            other = df[df.device != "T4"]
            ax.scatter(other.history, other.mse, s=35, color="white", edgecolor=color,
                       linewidth=1.6, zorder=4)
        ax.set(title=f"Прогноз на {horizon} ч", xlabel="История, ч", ylabel="MSE",
               xticks=[96, 192, 336, 720], xlim=(60, 760))
        ax.grid(axis="y", alpha=.22)
    fig.suptitle("ETTh1   /   Ошибка при одинаковой длине истории", fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.5, .92), frameon=False)
    fig.text(.5, .065, "Среднее ± одно стандартное отклонение по трём сидам. "
             "Все окна теста. Шкалы MSE различаются.", ha="center", fontsize=10)
    fig.text(.5, .022, "Полый маркер означает, что хотя бы один запуск выполнен на RTX 4050 или M4 Pro.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .11, 1, .84))
    fig.savefig(OUT / "windows.png", dpi=165)
    plt.close(fig)


def learning_curves(epochs, model):
    data = epochs[epochs.model == model]
    fig, axes = plt.subplots(5, 4, figsize=(14, 14))
    for i, ((history, horizon), group) in enumerate(data.groupby(["history", "horizon"])):
        for offset, (metric, label) in enumerate([("train", "обучение"), ("validation", "валидация")]):
            ax = axes[i // 2, 2 * (i % 2) + offset]
            for seed, df in group.groupby("seed"):
                ax.plot(df.epoch, df[metric], "o-", color=COLORS[seed], markersize=3, label=seed)
            ax.set_title(f"{history} → {horizon} ч   ·   {label}", fontsize=11, loc="left")
            ax.set(xlim=(.7, 10.3), xticks=[1, 3, 5, 7, 9, 10])
            ax.margins(y=.12)
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"{model}   /   ETTh1   /   MSE по эпохам", y=.99, fontsize=18)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.5, .967), frameon=False, title="Сид")
    fig.text(.5, .015, "История → горизонт. Ось X — эпоха. На каждом графике своя шкала MSE.",
             ha="center", fontsize=11)
    fig.tight_layout(rect=(.01, .035, .99, .934), h_pad=2)
    fig.savefig(OUT / f"{model}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    runs = pd.read_csv(ROOT / "data/metrics.csv")
    epochs = pd.read_csv(ROOT / "data/epochs.csv")
    if len(runs) != 90 or runs.duplicated(KEY).any() or epochs.duplicated(KEY + ["epoch"]).any():
        raise ValueError("Check duplicates and run count")
    if not epochs.groupby(KEY).size().index.equals(runs.set_index(KEY).index.sort_values()):
        raise ValueError("Run list and training logs differ")
    OUT.mkdir(exist_ok=True)
    table = window_table(runs)
    table.to_csv(ROOT / "window_table.csv", index=False, float_format="%.8f")
    compare_windows(table)
    for model in MODELS:
        learning_curves(epochs, model)
