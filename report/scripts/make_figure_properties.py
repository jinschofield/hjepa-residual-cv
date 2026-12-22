"""Figure fig:properties of the CV report (figures/properties.pdf): two properties of the top level, plain against residual.
Panel (a): the imagined move against the latent-action scale k, one line per training seed.
  Source: report/data/anchor_k_<env>.json (h_jepa/diag_anchor_k.py), disp_k<k>_median / disp_k1_median.
Panel (b): the keep share at push 0.25 after one predicted step, as a dumbbell chart.
  Source: report/data/fws_corr_dec9.json (diag_why, shift 0.25 of the way to a far real state).
The script also writes report/data/properties.json: per environment and model, the k = 4 ratios and the keep shares per training seed.
The canvas is 7.06 in wide, which is the text width of the report, such that the figure prints at the size at which it is drawn.
Run: /scratch/js16012/envs/hjepa/bin/python report/scripts/make_figure_properties.py   (from the repository root)"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figures")
sys.path.insert(0, HERE)
import figstyle
from figstyle import PLAIN, RESID, GREY, INK, MUTED, RULE
figstyle.apply()
ENVS = ["ant", "fourroom", "pusht", "cube", "scene"]
NAME = {"ant": "AntMaze", "fourroom": "FourRoom", "pusht": "Push-T", "cube": "Cube", "scene": "Scene"}
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
SEEDS = ["", "_ts43", "_ts44"]
ARMS = [("l2o_fixed2", "plain", PLAIN), ("l2o_fact_fixed2_resid", "residual", RESID)]
KS = [1, 1.1, 1.25, 1.5, 2, 3, 4]
W, H = 7.06, 1.76  # inches. On 22 Dec, the heading of Section 6.3 fit under the figure on its page at 1.80 in, and it did not fit at 1.88 in.
SMALL, NAMES, TITLE = 7.5, 8.0, 9.0  # font sizes in points


def load():
    """prop[env][arm] = (k = 4 ratios, keep shares), one value per training seed; curves[env][arm] = one list over KS per training seed."""
    fws = json.load(open(os.path.join(DATA, "fws_corr_dec9.json")))
    prop, curves = {}, {}
    for env in ENVS:
        K = json.load(open(os.path.join(DATA, "anchor_k_%s.json" % env)))
        pts = {p["m"]: p for p in fws[env]["pts"]}
        prop[env], curves[env] = {}, {}
        for arm, _, _ in ARMS:
            ex, fw, cv = [], [], []
            for s in SEEDS:
                m = PRE[env] + arm + s
                for k, v in K.items():
                    if k.split("/")[-1] == m and v.get("disp_k1_median"):
                        ex.append(v["disp_k4_median"] / v["disp_k1_median"])
                        cv.append([v["disp_k%g_median" % kk] / v["disp_k1_median"] for kk in KS])
                if m in pts and pts[m]["fwd"] is not None:
                    fw.append(pts[m]["fwd"])
            prop[env][arm] = (ex, fw)
            curves[env][arm] = cv
    return prop, curves


def draw(prop, curves):
    fig = plt.figure(figsize=(W, H))
    box = lambda x0, y0, x1, y1: [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]  # axes position from inches
    title = dict(fontsize=TITLE, weight=plt.rcParams["axes.titleweight"], color=INK, ha="left", va="top")
    y0, base = 0.36, 0.045  # bottom of every plot and baseline of the two x-axis labels, in inches

    # ---- (a) five panels, one per environment: imagined move against the latent-action scale ----
    left, right, top, gap = 0.44, 4.68, H - 0.36, 0.08  # the top leaves room for the panel title and the environment names
    w = (right - left - gap * (len(ENVS) - 1)) / len(ENVS)
    for j, env in enumerate(ENVS):
        ax = fig.add_axes(box(left + j * (w + gap), y0, left + j * (w + gap) + w, top))
        ax.grid(False)
        ax.axhline(2, color=RULE, lw=0.7, zorder=0)
        ax.axhline(1, color=MUTED, ls=(0, (1, 2)), lw=0.9, zorder=1)
        for arm, lab, col in ARMS:
            for y in curves[env][arm]:
                ax.plot(KS, y, color=col, lw=1.15, marker="o", ms=2.4, alpha=0.9, zorder=2)
        ax.set_xlim(0.72, 4.28); ax.set_ylim(0, 2.8)
        ax.set_xticks([1, 2, 3, 4]); ax.set_yticks([0, 1, 2])
        ax.tick_params(axis="both", labelsize=SMALL, labelcolor=MUTED, pad=3.5, labelleft=(j == 0))
        ax.set_title(NAME[env], fontsize=NAMES, weight="normal", color=INK, loc="left", pad=3)
    ta = fig.text(0.02 / W, (H - 0.015) / H, "(a) Imagined move against the latent-action scale", **title)
    # one legend for both panels, on the line of the panel titles (inside a panel it would cover the line at 2)
    x1 = ta.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi
    fig.legend([Line2D([], [], color=col, lw=1.15, marker="o", ms=2.4) for _, _, col in ARMS], [lab for _, lab, _ in ARMS],
               loc="upper left", bbox_to_anchor=((x1 + 0.28) / W, (H - 0.04) / H), ncol=2, fontsize=SMALL, labelcolor=INK,
               handlelength=1.5, columnspacing=1.3, borderpad=0, borderaxespad=0)
    fig.text(0.165 / W, (y0 + top) / 2 / H, "imagined move\n(× move at $k=1$)", rotation=90, ha="center", va="center",
             multialignment="center", linespacing=1.15, fontsize=SMALL, color=MUTED)
    fig.text((left + right) / 2 / W, base / H, "latent-action scale $k$", ha="center", va="baseline", fontsize=SMALL, color=MUTED)

    # ---- (b) dumbbell chart: keep share at push 0.25, one row per environment ----
    bl, b0, b1, btop = 4.82, 5.38, 7.04, H - 0.28  # left edge of the row labels, left and right edge of the plot, top of the plot
    ax = fig.add_axes(box(b0, y0, b1, btop))
    ax.grid(False)  # the value of each mean is printed, and a grid line would cross these labels
    for i, env in enumerate(ENVS):
        a, b = prop[env]["l2o_fixed2"][1], prop[env]["l2o_fact_fixed2_resid"][1]
        if not a or not b:
            continue
        ma, mb = float(np.mean(a)), float(np.mean(b))
        ax.plot([ma, mb], [i, i], color=GREY, lw=1.1, zorder=1)
        for vals, m, col, side, weight in ((a, ma, PLAIN, -1 if ma <= mb else 1, "normal"), (b, mb, RESID, 1 if ma <= mb else -1, "bold")):
            ax.scatter(vals, [i + 0.30] * len(vals), s=6.5, color=col, alpha=0.6, linewidth=0, zorder=2)
            ax.scatter([m], [i], s=40, color=col, edgecolor="white", linewidth=0.9, zorder=3)
            ax.annotate("%.2f" % m, (m, i), xytext=(6 * side, 0), textcoords="offset points", ha="right" if side < 0 else "left",
                        va="center", fontsize=SMALL, color=INK, weight=weight)
    ax.set_xlim(-0.167, 1.25); ax.set_ylim(len(ENVS) - 0.45, -0.5)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks(range(len(ENVS)), [NAME[e] for e in ENVS])
    ax.tick_params(axis="x", labelsize=SMALL, labelcolor=MUTED, pad=1.5, length=2, width=0.8, color=MUTED)
    ax.tick_params(axis="y", labelsize=SMALL, labelcolor=INK, pad=3.5)
    ax.spines["bottom"].set_bounds(0, 1)
    fig.text(bl / W, (H - 0.015) / H, "(b) Share of an off-data change kept", **title)
    xm = fig.transFigure.inverted().transform(ax.transData.transform((0.5, 0)))[0]
    fig.text(xm, base / H, "keep share at push 0.25", ha="center", va="baseline", fontsize=SMALL, color=MUTED)
    return fig


def problems(fig):
    """Labels that leave the canvas or overlap another label (empty when the layout is sound)."""
    r = fig.canvas.get_renderer()
    fig.draw(r)
    labs = [(t.get_text(), t.get_window_extent(r)) for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    out = ["leaves the canvas: %r" % s for s, bb in labs if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > fig.bbox.x1 or bb.y1 > fig.bbox.y1]
    for i, (s, bb) in enumerate(labs):
        out += ["overlap: %r and %r" % (s, s2) for s2, bb2 in labs[i + 1:] if bb.overlaps(bb2)]
    return out


def main():
    prop, curves = load()
    json.dump(prop, open(os.path.join(DATA, "properties.json"), "w"), indent=1)
    fig = draw(prop, curves)
    for p in problems(fig):
        print("WARNING, properties figure:", p)
    fig.savefig(os.path.join(FIG, "properties.pdf"), bbox_inches=Bbox([[0, 0], [W, H]]), metadata={"CreationDate": None})
    plt.close(fig)
    return prop


if __name__ == "__main__":
    main()
