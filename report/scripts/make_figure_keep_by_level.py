"""Figure fig:levels of the CV report (figures/keep_by_level.pdf): the keep share at each level, plain against residual.

Bars and dots (off the data). The keep share is the share of an off-data change that the predictor preserves after one step. The change
is a push of a tenth of the way toward a far real state (push 0.1).
  Source: report/data/keep_by_level.json, which is a copy of B.keep_0.1 from /scratch/js16012/tmp/bypass/collapse_dec10_<env>_{l1,up}.json
  (the median over the training seeds, as collapse_dec10_table.py). L3T is level 3 of the three-level plain model (training seed 42).
  A bar is the median over FourRoom, AntMaze, Push-T and Cube, and a dot is one environment.

Dashed line (on the data, added on 22 Dec). The line is the share that the plain level-2 predictor preserves of a difference between two
real states. The pairs are real level-2 segments from different episodes that have nearly the same latent action and nearby start states.
  Source: jobs/04_problem/forward_share_truth_dec10_<env>.json, field model_latent.median (the median over the pairs), which
  this script copies to report/data/keep_on_real_pairs.json. The value of an environment is the mean over the three training seeds of this
  median, which is the rule of the report text (AntMaze: 0.587). The line is the median of these values over the same four environments.
  Push-T: the stored median is NaN, because some pairs have two equal start states (their share is 0/0). For Push-T the script reads
  forward_share_truth_dec22_nz_pusht.json, where these pairs are left out and counted (forward_share_truth_dec22_nz.py, a copy of the
  first script with this one change). The line has no value at levels 1 and 3, as the pairs were measured at level 2 only.

Run: /scratch/js16012/envs/hjepa/bin/python report/scripts/make_figure_keep_by_level.py   (from the repository root)"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figures")
sys.path.insert(0, HERE)
import figstyle
from figstyle import PLAIN, RESID, INK
figstyle.apply()
EN = ["fourroom", "ant", "pusht", "cube"]
SRC = os.path.join(HERE, "..", "..", "jobs", "04_problem")   # the repository copies of the result files of /scratch/js16012/tmp/bypass
SEEDS = ["_ts42", "_ts43", "_ts44"]


def real_pairs():
    """Copy the keep share on real pairs from the result files to report/data/keep_on_real_pairs.json, and return the content of this file.
    If the result files are not on this machine, the stored copy is used."""
    out = os.path.join(DATA, "keep_on_real_pairs.json")
    if not all(os.path.exists(os.path.join(SRC, "forward_share_truth_dec10_%s.json" % e)) for e in EN):
        return json.load(open(out))
    rep = {"what": "share of the difference between two real start states that remains after one level-2 step, on pairs of real level-2 segments "
                   "from different episodes with nearly the same latent action and nearby start states (rules: forward_share_truth_prediction_dec10.md)",
           "statistic": "per training seed, the median over the pairs; per environment, the mean of this median over the training seeds 42, 43 and 44",
           "model": "the share that the predictor preserves on these pairs", "real": "the share that the real end states preserve on the same pairs",
           "envs": {}}
    for e in EN:
        name = "forward_share_truth_dec10_%s.json" % e
        d = json.load(open(os.path.join(SRC, name)))
        if any(math.isnan(d["%s/%s" % (m, s)][f]["median"]) for m in ("plain", "resid") for s in SEEDS for f in ("model_latent", "real_latent")):
            name = "forward_share_truth_dec22_nz_%s.json" % e          # the pairs with two equal start states are left out
            d = json.load(open(os.path.join(SRC, name)))
        rep["envs"][e] = {"source": name}
        for m in ("plain", "resid"):
            mod = [d["%s/%s" % (m, s)]["model_latent"]["median"] for s in SEEDS]
            rea = [d["%s/%s" % (m, s)]["real_latent"]["median"] for s in SEEDS]
            if any(math.isnan(v) for v in mod + rea):
                raise SystemExit("the keep share on real pairs of %s / %s is NaN in %s" % (e, m, name))
            rep["envs"][e][m] = {"model_per_seed": mod, "real_per_seed": rea, "model": float(np.mean(mod)), "real": float(np.mean(rea)),
                                 "n_pairs": [d["%s/%s" % (m, s)]["n_pairs"] for s in SEEDS],
                                 "pairs_left_out": [d["%s/%s" % (m, s)]["model_latent"].get("n_zero_start_difference", 0) for s in SEEDS]}
    rep["level2_median_over_envs"] = {"%s_%s" % (m, f): float(np.median([rep["envs"][e][m][f] for e in EN])) for m in ("plain", "resid") for f in ("model", "real")}
    json.dump(rep, open(out, "w"), indent=1)
    return rep


KL = json.load(open(os.path.join(DATA, "keep_by_level.json")))
RP = real_pairs()
ON_DATA = RP["level2_median_over_envs"]["plain_model"]
plt.rcParams.update({"axes.grid": True})
fig, ax = plt.subplots(figsize=(3.45, 2.2))
LEV = [("L1", "Level 1\nreal actions"), ("L2", "Level 2\nlatent actions"), ("L3T", "Level 3\nthree-level model")]
for i, (lev, lab) in enumerate(LEV):
    for k, (model, col) in enumerate([("plain", PLAIN), ("resid", RESID)]):
        vals = [KL[e].get("%s/%s" % (lev, model), {}).get("median") for e in EN]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        xk = i + (k - 0.5) * 0.38; m = float(np.median(vals))
        ax.bar(xk, m, 0.34, color=col, label={"plain": "plain", "resid": "residual"}[model] if i == 0 else None)
        ax.scatter(xk + np.linspace(-0.09, 0.09, len(vals)), vals, color="white", edgecolor=INK, linewidth=0.6, s=10, zorder=3)
        ax.text(xk, max(vals) + 0.04, "%.2f" % m, ha="center", fontsize=7.5, color=INK)
# the dashed line: what the plain level-2 predictor preserves of a difference between two real states (level 2 only)
x0, x1 = 1 - 0.19 - 0.17 - 0.06, 1 + 0.19 + 0.17 + 0.06
ax.plot([x0, x1], [ON_DATA, ON_DATA], color=INK, lw=1.0, ls=(0, (3, 2)), zorder=4)
# the label stands in the free space above the plain bar of level 2, between the residual bars of levels 1 and 2
ax.text(0.69, ON_DATA + 0.03, "between real\nstates: %.2f" % ON_DATA, ha="center", va="bottom", fontsize=7.5, color=INK, linespacing=1.1)
ax.set_xticks(range(3), [l for _, l in LEV], fontsize=7.5); ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("keep share", fontsize=8); ax.legend(loc="upper right", ncol=1, fontsize=7.5)
fig.savefig(os.path.join(FIG, "keep_by_level.pdf")); plt.close(fig)
print("wrote figures/keep_by_level.pdf; dashed line (plain, level 2, between real states, median over %d environments): %.3f" % (len(EN), ON_DATA))
for e in EN:
    print("  %-9s plain: model %.3f, real %.3f | residual: model %.3f, real %.3f | source %s" % (e, RP["envs"][e]["plain"]["model"], RP["envs"][e]["plain"]["real"],
                                                                                              RP["envs"][e]["resid"]["model"], RP["envs"][e]["resid"]["real"], RP["envs"][e]["source"]))
print("  medians over the environments:", {k: round(v, 3) for k, v in RP["level2_median_over_envs"].items()})
