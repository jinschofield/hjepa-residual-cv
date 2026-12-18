"""Redraws only figures/single_level.pdf from data/lower_level_dec9.json (the same block as in make_figures.py).
Run: /scratch/js16012/envs/hjepa/bin/python report/scripts/make_figure_single_level.py   (from the repository root)"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figures")
PLAIN, RESID, GREY = "#C96A12", "#2E6BD9", "#8A94A0"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

LL = json.load(open(os.path.join(DATA, "lower_level_dec9.json")))
envs = ["FourRoom", "Cube", "Push-T", "Scene", "AntMaze", "Reacher"]
fig, ax = plt.subplots(figsize=(4.6, 2.1))
for i, e in enumerate(envs):
    for k, (arm, col) in enumerate([("ordinary", PLAIN), ("residual", RESID)]):
        v = LL[e][arm]; xk = i + (k - 0.5) * 0.36
        if v is None:
            ax.text(xk, 3, "pending", rotation=90, ha="center", va="bottom", fontsize=6, color=GREY)
            continue
        ax.bar(xk, np.mean(v), 0.33, color=col, label=arm if i == 0 else None)
        ax.scatter([xk] * len(v), v, color="k", s=4, zorder=3)
        ax.text(xk, np.mean(v) + 3, "%.0f" % np.mean(v), ha="center", fontsize=6.5)
ax.set_xticks(range(len(envs)), envs, fontsize=7.5); ax.set_ylim(0, 112); ax.set_ylabel("tasks solved (%)")
ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "single_level.pdf")); plt.close(fig)
