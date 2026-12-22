"""Extra figures for the CV report: H-JEPA schematic, demo strip, overshoot curves, open-loop error growth.
Run from the repository root:  /scratch/js16012/envs/hjepa/bin/python report/scripts/make_figures_extra.py
Sources: the schematic is drawn here; the demo strip reads frames from the talk video (made by scripts/demo_video/render_video.py);
the curves read report/data/anchor_k_<env>.json (h_jepa/diag_anchor_k.py); error growth reads results/diag/compose2.json
(h_jepa/diag_compose2.py, copied to report/data/compose2.json)."""
import json, os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figures")
HOME = os.environ.get("HJEPA_HOME", "/scratch/js16012/hjepa_home")
VIDEO = "/scratch/js16012/hjepa_talks/cv_thu/video/demo_task30.mp4"
import sys
sys.path.insert(0, HERE)
import figstyle
from figstyle import PLAIN, RESID, NAVY, PLAIN_T, RESID_T, INK, MUTED, RULE
GREY = "#6B7480"
figstyle.apply()
plt.rcParams.update({"axes.grid": False})
ENVS = ["ant", "fourroom", "pusht", "cube", "scene"]
NAME = {"ant": "AntMaze", "fourroom": "FourRoom", "pusht": "Push-T", "cube": "Cube", "scene": "Scene"}
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
SEEDS = ["", "_ts43", "_ts44"]


# ---------- (1) H-JEPA schematic and the two predictor forms ----------
def box(ax, x, y, w, h, text, fc="white", ec=NAVY, fs=8, bold=False, col=None, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=col or INK, weight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, col=MUTED, ls="-", lw=1.3, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9, color=col, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


def state(ax, x, y, lab, fc=NAVY, ec=NAVY, tc="white"):
    ax.add_patch(plt.Circle((x, y), 0.34, fc=fc, ec=ec, lw=1.5, zorder=3))
    ax.text(x, y, lab, ha="center", va="center", fontsize=7.5, color=tc, zorder=4)


fig, ax = plt.subplots(figsize=(7.1, 2.75))
ax.set_xlim(0, 14.2); ax.set_ylim(-0.25, 5.45); ax.set_aspect("equal"); ax.axis("off")
# two lanes
ax.add_patch(FancyBboxPatch((0.1, 3.35), 8.5, 1.95, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#F4F6FA", ec="none"))
ax.add_patch(FancyBboxPatch((0.1, -0.15), 8.5, 3.3, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#FAFAF7", ec="none"))
ax.text(0.3, 5.0, "Level 2", fontsize=8.5, color=INK, weight="bold"); ax.text(1.5, 5.0, "long steps, latent actions", fontsize=7.5, color=MUTED)
ax.text(4.35, 2.8, "Level 1", fontsize=8.5, color=INK, weight="bold"); ax.text(4.35, 2.45, "short steps, real actions", fontsize=7.5, color=MUTED)
# level 1: frames -> states, real actions
XS = [1.0, 3.0, 5.0]
for i, x in enumerate(XS):
    box(ax, x - 0.6, 0.05, 1.2, 0.62, "frame %s" % ("t", "t+1", "t+2")[i], fc="white", ec=RULE, fs=7.2, col=MUTED)
    arrow(ax, x, 0.7, x, 1.2, lw=1.0)
    state(ax, x, 1.58, (r"$z_t$", r"$z_{t+1}$", r"$z_{t+2}$")[i])
    if i < 2:
        arrow(ax, x + 0.38, 1.58, XS[i + 1] - 0.38, 1.58)
        ax.text(x + 1.0, 1.15, "real action", ha="center", fontsize=6.2, color=MUTED)
# action encoder
box(ax, 2.1, 2.2, 1.8, 0.48, "action encoder", fs=7.2, fc="white", ec=MUTED)
arrow(ax, 2.0, 1.72, 2.5, 2.18, ls=":", lw=1.0); arrow(ax, 4.0, 1.72, 3.5, 2.18, ls=":", lw=1.0)
# level 2
state(ax, 1.0, 4.25, r"$z_t$"); state(ax, 5.0, 4.25, r"$z_{t+2}$")
arrow(ax, 1.38, 4.25, 4.62, 4.25, lw=1.8, col=NAVY)
arrow(ax, 3.0, 2.72, 3.0, 4.15, lw=1.0)
ax.text(3.0, 4.45, r"latent action $u$", ha="center", fontsize=7.2, color=INK)
# planning
state(ax, 7.6, 4.25, "", fc="white", ec=PLAIN)
arrow(ax, 5.38, 4.25, 7.22, 4.25, col=PLAIN, ls=(0, (4, 2)), lw=1.8)
ax.text(6.3, 4.47, r"searched $u$", ha="center", fontsize=7.2, color=PLAIN, weight="bold")
ax.text(6.3, 3.62, "found by\ngradient descent", ha="center", va="center", fontsize=6.8, color=MUTED, linespacing=1.15)
arrow(ax, 7.6, 3.88, 7.6, 2.0, col=PLAIN, ls=(0, (4, 2)), lw=1.2)
ax.text(7.6, 1.62, "waypoint\nfor level 1", ha="center", va="center", fontsize=7.2, color=PLAIN, linespacing=1.15)
ax.text(7.6, 4.82, "imagined state", ha="center", fontsize=6.8, color=MUTED)


# predictor cards, each with a small block diagram
def card(y0, h, col, tint, title, eq, skip):
    ax.add_patch(FancyBboxPatch((9.1, y0), 5.0, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=tint, ec=col, lw=1.2))
    ax.text(9.35, y0 + h - 0.38, title, fontsize=8.5, color=col, weight="bold")
    if skip:
        ax.text(9.35, y0 + h - 0.85, eq, fontsize=8.5, color=INK)
    else:
        ax.text(13.85, y0 + h - 0.38, eq, fontsize=8.5, color=INK, ha="right")
    yr = y0 + 0.62
    ax.text(9.75, yr, r"$z_t,\,u_t$", ha="center", va="center", fontsize=8.5, color=INK)
    arrow(ax, 10.25, yr, 10.8, yr, col=INK, lw=1.1)
    box(ax, 10.82, yr - 0.3, 0.8, 0.6, r"$P_\theta$", fc="white", ec=INK, fs=8.5)
    if skip:
        arrow(ax, 11.64, yr, 12.28, yr, col=INK, lw=1.1)
        ax.add_patch(plt.Circle((12.5, yr), 0.2, fc="white", ec=col, lw=1.3)); ax.text(12.5, yr, "+", ha="center", va="center", fontsize=9, color=col, weight="bold")
        arrow(ax, 12.72, yr, 13.15, yr, col=INK, lw=1.1)
        ax.plot([9.6, 9.6, 12.5], [yr + 0.25, yr + 0.8, yr + 0.8], color=col, lw=1.5, solid_capstyle="round")
        arrow(ax, 12.5, yr + 0.8, 12.5, yr + 0.22, col=col, lw=1.5)
        ax.text(11.05, yr + 0.9, r"the copy of $z_t$", ha="center", va="bottom", fontsize=7.2, color=col)
    else:
        arrow(ax, 11.64, yr, 13.15, yr, col=INK, lw=1.1)
    ax.text(13.55, yr, r"$\hat z_{t+1}$", ha="center", va="center", fontsize=8.5, color=INK)


card(3.6, 1.7, PLAIN, PLAIN_T, "plain predictor", r"$\hat z_{t+1} = P_\theta(z_t, u_t)$", False)
card(0.0, 3.1, RESID, RESID_T, "residual predictor", r"$\hat z_{t+1} = z_t + P_\theta(z_t, u_t)$", True)
ax.text(11.6, 0.14, "", fontsize=1)
fig.savefig(os.path.join(FIG, "schematic.pdf")); plt.close(fig)

# ---------- (2) demo strip: AntMaze task 30, plain (top) and residual (bottom) ----------
try:
    import cv2
    cap = cv2.VideoCapture(VIDEO); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    idx = [0, n // 3, 2 * n // 3, n - 1]; frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    # each 1920x1080 frame holds two 920x920 panels: plain at x 20..940, residual at x 980..1900, y 110..1030
    fig, ax = plt.subplots(2, 4, figsize=(7.0, 3.6))
    for c, (i, f) in enumerate(zip(idx, frames)):
        for r, (x0, lab, col) in enumerate([(20, "plain", PLAIN), (980, "residual", RESID)]):
            ax[r, c].imshow(f[110:1030, x0:x0 + 920]); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            for s in ax[r, c].spines.values():
                s.set_visible(True); s.set_edgecolor(col); s.set_linewidth(2.0)
            if c == 0:
                ax[r, c].set_ylabel(lab, color=col, fontsize=12, weight="bold")
        ax[0, c].set_title("%.0f s of %.0f s" % (i / fps, (n - 1) / fps), fontsize=11, weight="normal", color=MUTED, loc="center", pad=4)
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "demo_strip.pdf"), dpi=170); plt.close(fig)
except Exception as e:  # the video lives outside the repository
    print("demo strip skipped:", e)

# ---------- (3) overshoot curves: imagined move against latent-action scale ----------
KS = [1, 1.1, 1.25, 1.5, 2, 3, 4]
fig, ax = plt.subplots(1, 5, figsize=(7.0, 1.9), sharey=True)
for j, env in enumerate(ENVS):
    K = json.load(open(os.path.join(DATA, "anchor_k_%s.json" % env)))
    for arm, col in (("l2o_fixed2", PLAIN), ("l2o_fact_fixed2_resid", RESID)):
        for s in SEEDS:
            m = PRE[env] + arm + s
            for k, v in K.items():
                if k.split("/")[-1] == m and v.get("disp_k1_median"):
                    y = [v["disp_k%g_median" % kk] / v["disp_k1_median"] for kk in KS]
                    ax[j].plot(KS, y, color=col, lw=1.2, marker="o", ms=2.5, alpha=0.85)
    ax[j].axhline(1, color=GREY, ls=":", lw=0.8); ax[j].set_title(NAME[env], fontsize=8.5)
    ax[j].set_xlabel("latent-action scale $k$", fontsize=7.5); ax[j].set_xticks([1, 2, 3, 4])
    for sp in ("top", "right"):
        ax[j].spines[sp].set_visible(False)
ax[0].set_ylabel("imagined move\n(x move at $k=1$)", fontsize=7.5)
ax[0].plot([], [], color=PLAIN, label="plain"); ax[0].plot([], [], color=RESID, label="residual"); ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "overshoot_curves.pdf")); plt.close(fig)

# ---------- (4) open-loop error growth (accuracy check against Terver et al.) ----------
src = os.path.join(HOME, "results", "diag", "compose2.json")
if os.path.exists(src):
    shutil.copy(src, os.path.join(DATA, "compose2.json"))
C = json.load(open(os.path.join(DATA, "compose2.json")))
fig, ax = plt.subplots(1, 5, figsize=(7.0, 1.9))
for j, env in enumerate(ENVS):
    for arm, col in (("l2o_fixed2", PLAIN), ("l2o_fact_fixed2_resid", RESID)):
        for s in SEEDS:
            key = "%s/%s%s%s" % (env, PRE[env], arm, s)
            if key in C:
                y = C[key]["open_loop_rel"]; ax[j].plot(range(1, len(y) + 1), y, color=col, lw=1.2, marker="o", ms=2.5, alpha=0.85)
    ax[j].set_title(NAME[env], fontsize=8.5); ax[j].set_xlabel("segments ahead", fontsize=7.5)
    for sp in ("top", "right"):
        ax[j].spines[sp].set_visible(False)
ax[0].set_ylabel("open-loop error\n(x no-change baseline)", fontsize=7.5)
ax[0].plot([], [], color=PLAIN, label="plain"); ax[0].plot([], [], color=RESID, label="residual"); ax[0].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "error_growth.pdf")); plt.close(fig)
print("done")

# ---------- (5) trajectories (task 30) and the two failure moments (task 35), from stills of the demo videos ----------
# Stills are made by scripts/demo_video/render_video.py; the failure task and moments follow scripts/demo_video/RULE_failure_task.md.
try:
    from PIL import Image
    VD = os.path.dirname(VIDEO)
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.95))
    for a, (fn, lab, col) in zip(ax, [("task30_plain_last.png", "plain", PLAIN), ("task30_residual_last.png", "residual", RESID)]):
        im = Image.open(os.path.join(VD, fn)).convert("RGB"); w, h = im.size
        a.imshow(im.crop((20, 110, w - 20, h - 50))); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(True); s.set_edgecolor(col); s.set_linewidth(1.6)
        a.set_title(lab, color=col, fontsize=9, loc="center", pad=4)
    fig.subplots_adjust(wspace=0.04); fig.savefig(os.path.join(FIG, "trajectories.pdf"), dpi=300); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.75))
    for a, (fn, lab) in zip(ax, [("demo_task35_wall.png", "(a) move through a wall"), ("demo_task35_lost.png", "(b) progress lost")]):
        im = Image.open(os.path.join(VD, fn)).convert("RGB")
        a.imshow(im.crop((130, 300, 590, 640))); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(True); s.set_edgecolor(PLAIN); s.set_linewidth(1.6)
        a.set_title(lab, color=INK, fontsize=7.5, loc="center", pad=4, weight="normal")
    fig.subplots_adjust(wspace=0.04); fig.savefig(os.path.join(FIG, "failures.pdf"), dpi=300); plt.close(fig)
except Exception as e:
    print("trajectory and failure figures skipped:", e)

# ---------- (6) keep share by level (the talk's "worse at higher levels" figure) ----------
# data/keep_by_level.json is a copy of B.keep_0.1 from /scratch/js16012/tmp/bypass/collapse_dec10_<env>_{l1,up}.json
# (median over training seeds, as collapse_dec10_table.py). L3T is level 3 of the three-level plain model (training seed 42).
KL = json.load(open(os.path.join(DATA, "keep_by_level.json")))
plt.rcParams.update({"axes.grid": True})
fig, ax = plt.subplots(figsize=(3.45, 2.2))
LEV = [("L1", "Level 1\nreal actions"), ("L2", "Level 2\nlatent actions"), ("L3T", "Level 3\nthree-level model")]
EN = ["fourroom", "ant", "pusht", "cube"]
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
ax.set_xticks(range(3), [l for _, l in LEV], fontsize=7.5); ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("keep share", fontsize=8); ax.legend(loc="upper right", ncol=1, fontsize=7.5)
fig.savefig(os.path.join(FIG, "keep_by_level.pdf")); plt.close(fig)
