"""Rebuild the test-set checks from the 36 core summaries, without training."""
import json
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_table import ROOT, load


def main():
    config = json.loads((ROOT / "configs/core.json").read_text())
    models = list(config["models"])
    horizons = config["horizons"]
    runs = load(ROOT / "runs/core")
    keys = [(r["model"], r["pred_len"], r["seed"]) for r in runs]
    if sorted(keys) != sorted(product(models, horizons, config["seeds"])):
        raise ValueError("Check missing or duplicate model, horizon and seed combinations")

    batches, steps, epochs = [], [], []
    for r in runs:
        model, t = r["model"], r["pred_len"]
        full = r["eval"]
        for batch, cut in full["drop_last"].items():
            batches.append((model, t, int(batch), full["n_windows"], cut["dropped"],
                            full["mse"], cut["mse"], full["mae"], cut["mae"]))

        curve = full["mse_per_step"]
        steps.append((model, t, full["mse"], curve[0], np.mean(curve[-11:-1]), curve[-1]))

        # Both values come from the logged Test Loss, averaged over batches.
        if model == "DLinear":
            best_val = min(r["epochs"], key=lambda row: row[2])
            best_test = min(r["epochs"], key=lambda row: row[3])
            epochs.append((t, best_val[3], best_test[3]))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(batches, columns=["model", "T", "batch", "windows", "dropped",
                                        "mse_full", "mse_drop", "mae_full", "mae_drop"])
    df = df.groupby(["T", "batch", "model"]).mean()
    df[["windows", "dropped"]] = df[["windows", "dropped"]].astype(int)
    df["mse_change_pct"] = 100 * (df.mse_drop / df.mse_full - 1)
    df.to_csv(out / "drop_last.csv", float_format="%.8f")

    df = pd.DataFrame(steps, columns=["model", "T", "full", "first", "preceding_10", "last"])
    df.groupby(["T", "model"]).mean().to_csv(out / "steps.csv", float_format="%.8f")

    df = pd.DataFrame(epochs, columns=["T", "test_at_best_validation", "min_test"])
    df.groupby("T").mean().to_csv(out / "epoch_choice.csv", float_format="%.8f")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharey=True)
    for ax, t in zip(axes.flat, horizons):
        for model in models:
            curves = [r["eval"]["mse_per_step"] for r in runs
                      if r["model"] == model and r["pred_len"] == t]
            ax.plot(range(1, t + 1), np.mean(curves, axis=0), label=model, linewidth=1.4)
        ax.set(title=f"Прогноз на {t} ч", xlim=(1, t))
        ax.grid(alpha=.2)
    fig.supxlabel("Час прогноза")
    fig.supylabel("MSE по трём сидам")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / "mse_per_step.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
