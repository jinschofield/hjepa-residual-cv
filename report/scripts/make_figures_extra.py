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
PLAIN, RESID, NAVY, GREY = "#C96A12", "#2E6BD9", "#14213D", "#6B7480"
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
ENVS = ["ant", "fourroom", "pusht", "cube", "scene"]
NAME = {"ant": "AntMaze", "fourroom": "FourRoom", "pusht": "Push-T", "cube": "Cube", "scene": "Scene"}
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
SEEDS = ["", "_ts43", "_ts44"]


# ---------- (1) H-JEPA schematic and the two predictor forms ----------
def box(ax, x, y, w, h, text, fc="white", ec=NAVY, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=NAVY, weight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, col=GREY, ls="-", lw=1.4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=col, lw=lw, linestyle=ls))


fig, ax = plt.subplots(figsize=(7.0, 2.6))
ax.set_xlim(0, 14); ax.set_ylim(-0.55, 5.2); ax.axis("off")
# level 1: frames -> states, real actions
for i, x in enumerate([0.3, 2.3, 4.3]):
    box(ax, x, 0.2, 1.2, 0.8, "frame %s" % ("t", "t+1", "t+2")[i], fc="#F2F4F7")
    arrow(ax, x + 0.6, 1.0, x + 0.6, 1.55)
    ax.add_patch(plt.Circle((x + 0.6, 1.85), 0.28, color=NAVY))
    if i < 2:
        arrow(ax, x + 0.9, 1.85, x + 2.3, 1.85)
        ax.text(x + 1.6, 1.5, "real action", ha="center", fontsize=6.5, color=GREY)
ax.text(0.3, -0.45, "Level 1: small steps, real actions", fontsize=8, color=NAVY, weight="bold")
# action encoder
box(ax, 1.9, 2.75, 1.8, 0.6, "action encoder", fs=7)
arrow(ax, 1.6, 2.05, 2.3, 2.75, col=GREY, ls=":")
arrow(ax, 3.6, 2.05, 3.2, 2.75, col=GREY, ls=":")
# level 2
ax.add_patch(plt.Circle((0.9, 4.25), 0.3, color=NAVY)); ax.add_patch(plt.Circle((4.9, 4.25), 0.3, color=NAVY))
arrow(ax, 1.2, 4.25, 4.6, 4.25, col=GREY, lw=2)
arrow(ax, 2.8, 3.35, 2.8, 4.1)
ax.text(2.9, 3.7, "latent action $u$", fontsize=7, color=NAVY)
ax.text(0.3, 4.75, "Level 2: big steps, latent actions", fontsize=8, color=NAVY, weight="bold")
arrow(ax, 0.9, 3.95, 0.9, 2.15, col=GREY, ls="--", lw=0.9); arrow(ax, 4.9, 3.95, 4.9, 2.15, col=GREY, ls="--", lw=0.9)
# planning
ax.add_patch(plt.Circle((7.4, 4.25), 0.3, fc="white", ec=PLAIN, lw=1.6))
arrow(ax, 5.2, 4.25, 7.1, 4.25, col=PLAIN, ls="--", lw=2)
ax.text(6.15, 4.55, "searched $u$", ha="center", fontsize=7, color=PLAIN)
ax.text(6.15, 3.5, "planned by\ngradient descent", ha="center", fontsize=7, color=PLAIN)
arrow(ax, 7.4, 3.95, 7.4, 2.25, col=PLAIN, ls="--", lw=1)
ax.text(7.55, 3.0, "waypoint\nfor level 1", fontsize=7, color=GREY)
# predictor forms
box(ax, 9.0, 3.3, 4.8, 1.5, "", fc="#FBF1E7", ec=PLAIN)
ax.text(11.4, 4.45, "plain predictor", ha="center", fontsize=8, color=PLAIN, weight="bold")
ax.text(11.4, 3.75, r"$\hat z_{t+1} = P_\theta(z_t, u_t)$", ha="center", fontsize=10, color=NAVY)
box(ax, 9.0, 0.9, 4.8, 1.9, "", fc="#EAF0FB", ec=RESID)
ax.text(11.4, 2.45, "residual predictor", ha="center", fontsize=8, color=RESID, weight="bold")
ax.text(11.4, 1.8, r"$\hat z_{t+1} = z_t + P_\theta(z_t, u_t)$", ha="center", fontsize=10, color=NAVY)
ax.text(11.4, 1.25, r"the copy $z_t$: identity Jacobian;" + "\n" + r"default answer $=$ no move", ha="center", fontsize=6.8, color=GREY)
fig.tight_layout(pad=0.2); fig.savefig(os.path.join(FIG, "schematic.pdf")); plt.close(fig)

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
                s.set_edgecolor(col); s.set_linewidth(1.5)
            if c == 0:
                ax[r, c].set_ylabel(lab, color=col, fontsize=9, weight="bold")
        ax[0, c].set_title("video %.0f s of %.0f" % (i / fps, (n - 1) / fps), fontsize=7.5)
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
