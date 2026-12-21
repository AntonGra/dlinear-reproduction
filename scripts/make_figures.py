"""Figures of the report, from saved results, without training.

    python scripts/make_figures.py

per_step:  MSE on every forecast step, core runs, mean over 3 seeds (runs/core/*/summary.json).
windows:   MSE vs history window with the same window for all models (extension/window_table.csv).
           Hollow markers are points not computed on T4.
Writes results/figures/{per_step,windows}.{pdf,png}.
"""
import csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "results", "figures")
os.makedirs(OUT, exist_ok=True)
FONT = "DejaVu Sans"
for f in ("/System/Library/Fonts/Supplemental/PTSans.ttc",):  # the report font, if the system has it
    if os.path.exists(f):
        fm.fontManager.addfont(f)
        FONT = "PT Sans"
plt.rcParams.update({
    "font.family": FONT, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
COL = {"DLinear": "#257de0", "FEDformer": "#f47230", "Autoformer": "#00b894"}
MODELS = ["DLinear", "FEDformer", "Autoformer"]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, name + "." + ext), dpi=200)
    print("записал results/figures/" + name + ".pdf, .png")


# 1. MSE per forecast step, core runs, mean over 3 seeds
steps = {}
for p in glob.glob(os.path.join(REPO, "runs/core/*/summary.json")):
    d = json.load(open(p))
    steps.setdefault((d["model"], d["pred_len"]), []).append(d["eval"]["mse_per_step"])
fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), sharey=False)
for ax, T in zip(axes.flat, (96, 192, 336, 720)):
    for m in MODELS:
        a = np.array(steps[(m, T)]).mean(axis=0)
        ax.plot(np.arange(1, T + 1), a, color=COL[m], lw=1.2, label=m)
    ax.set_title(f"Горизонт {T} ч", loc="left")
    ax.set_xlim(1, T)
for ax in axes[1]:
    ax.set_xlabel("Шаг прогноза, ч")
for ax in axes[:, 0]:
    ax.set_ylabel("MSE")
axes[0, 0].legend(loc="lower right", handlelength=1.5)
fig.tight_layout()
save(fig, "per_step")

# 2. Extension: MSE vs history window, equal window for all models
rows = list(csv.DictReader(open(os.path.join(REPO, "extension", "window_table.csv"))))
W = [96, 192, 336, 720]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
for ax, H in zip(axes, (96, 720)):
    for m in MODELS:
        r = {int(x["history"]): x for x in rows if x["model"] == m and int(x["horizon"]) == H}
        y = np.array([float(r[w]["mse"]) for w in W]); s = np.array([float(r[w]["mse_sd"]) for w in W])
        ax.plot(W, y, color=COL[m], lw=1.5, zorder=2)
        ax.errorbar(W, y, yerr=s, fmt="none", ecolor=COL[m], elinewidth=1, capsize=2.5, zorder=2)
        for w, v in zip(W, y):
            t4 = r[w]["device"] == "T4"
            ax.plot(w, v, "o", ms=5.5, mec=COL[m], mew=1.3, mfc=COL[m] if t4 else "white", zorder=3)
        ax.annotate(m, (W[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    color="#191919", fontsize=8.5)
    ax.set_xscale("log", base=2); ax.set_xticks(W); ax.set_xticklabels([str(w) for w in W])
    ax.minorticks_off(); ax.set_xlim(80, 1100)
    ax.set_title(f"Прогноз на {H} ч", loc="left"); ax.set_xlabel("Окно истории, ч")
axes[0].set_ylabel("MSE")
fig.tight_layout()
save(fig, "windows")
