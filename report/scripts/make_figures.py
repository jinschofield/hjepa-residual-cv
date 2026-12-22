"""Figures for the CV report. Every number comes from a result file; the source is named next to each block.
Run: /scratch/js16012/envs/hjepa/bin/python report/scripts/make_figures.py   (from the repository root)
Result trees live under $HJEPA_HOME/results (default /scratch/js16012/hjepa_home/results); small JSON copies are in report/data."""
import glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figures")
R = os.path.join(os.environ.get("HJEPA_HOME", "/scratch/js16012/hjepa_home"), "results")
import sys
sys.path.insert(0, HERE)
import figstyle
from figstyle import PLAIN, RESID, NAVY, GREY, TEAL, PLAIN_T, RESID_T, INK, MUTED, RULE, value
figstyle.apply()
ENVS = ["ant", "fourroom", "pusht", "cube", "scene"]
NAME = {"ant": "AntMaze", "fourroom": "FourRoom", "pusht": "Push-T", "cube": "Cube", "scene": "Scene", "reacher": "Reacher"}
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
SEEDS = ["", "_ts43", "_ts44"]


def metric(path):
    """success_rate from metrics.yaml; if missing, the share of finished task chunks that succeeded (marked partial)."""
    m = os.path.join(path, "metrics.yaml")
    if os.path.exists(m):
        x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
        return float(x.group(1)), False
    ch = glob.glob(os.path.join(path, "chunks", "*.json"))
    if not ch:
        return None, False
    ok = sum('"episode_successes": [true]' in open(c).read() for c in ch)
    return 100.0 * ok / len(ch), True


# ---------- Figure 1: success, near goals (deck numbers) and far goals (result files) ----------
# Near goals: means over 3 training x 3 planner seeds x 50 tasks (AntMaze to Cube), 1 training seed (Scene, Reacher).
# FourRoom residual: 99 (seven complete runs 100/98/98/98/100/100/100 and two partial). Scene: default 20-step goals, 49.3 -> 42.0.
# Source: advisor deck slide "Fix 1: the residual predictor" (notes), computed from results/<arm>_fd2/<env>_l2_seg/p*/metrics.yaml.
NEAR = {"AntMaze": (35, 49), "FourRoom": (70, 99), "Push-T": (39, 48), "Cube": (43, 56), "Scene": (49, 42), "Reacher": (97, 100)}
# Far goals: training seed 42, planner seeds 42/43/44.
FAR = {"FourRoom\n(3 doors)": ("fourroom_{}_fd2/cpu_c3", "fourroom_hjepa_l2/cpu_flat_c3"),
       "AntMaze\n(5 cells)": ("{}_fd2/ant_l2_seg_d5", None)}
ARMS = [("l2o_fixed2", "plain", PLAIN), ("l2o_rand_uni", "length loss alone", TEAL),
        ("l2o_fact_fixed2_resid", "residual alone", RESID), ("l2o_fact_uni_resid", "residual + length loss", NAVY)]
far = {}
for env, (pat, _) in FAR.items():
    far[env] = []
    for arm, lab, col in ARMS:
        vals = []
        for d in glob.glob(os.path.join(R, pat.format(arm))):
            for p in sorted(glob.glob(os.path.join(d, "p4?"))):
                v, part = metric(p)
                if v is not None and not part:
                    vals.append(v)
        far[env].append((lab, col, vals))
json.dump({k: [(a, v) for a, _, v in rows] for k, rows in far.items()}, open(os.path.join(DATA, "far_goals.json"), "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.55), gridspec_kw={"width_ratios": [1.75, 1], "wspace": 0.12})
bw = 0.36
for i, (e, (a, b)) in enumerate(NEAR.items()):
    ax[0].bar(i - bw / 2, a, bw * 0.92, color=PLAIN, label="plain" if i == 0 else None)
    ax[0].bar(i + bw / 2, b, bw * 0.92, color=RESID, label="residual" if i == 0 else None)
    value(ax[0], i - bw / 2, a, "%d" % a); value(ax[0], i + bw / 2, b, "%d" % b, weight="bold")
    d = b - a
    ax[0].text(i, -27, ("+%d" % d) if d > 0 else ("\u2212%d" % -d), ha="center", va="center", fontsize=7.5, weight="bold",
               color=RESID if d > 0 else MUTED, bbox=dict(boxstyle="round,pad=0.25", fc=RESID_T if d > 0 else "#EEF0F3", ec="none"), clip_on=False)
ax[0].set_xticks(range(len(NEAR)), list(NEAR)); ax[0].set_ylim(0, 130); ax[0].set_yticks([0, 25, 50, 75, 100]); ax[0].set_ylabel("tasks solved (%)")
ax[0].set_title("(a) Standard goals"); ax[0].tick_params(axis="x", labelsize=7.2); ax[0].set_xlim(-0.6, len(NEAR) - 0.4); ax[0].legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.03), columnspacing=1.2)
ax[0].text(-0.62, -27, "change", ha="right", va="center", fontsize=7.5, color=MUTED, clip_on=False)
w = 0.2
for j, (env, rows) in enumerate(far.items()):
    for k, (lab, col, vals) in enumerate(rows):
        m = np.mean(vals) if vals else np.nan
        xk = j + (k - 1.5) * w
        ax[1].bar(xk, m, w * 0.9, color=col, label=lab if j == 0 else None)
        ax[1].scatter([xk] * len(vals), vals, color="white", edgecolor=INK, linewidth=0.6, s=9, zorder=3)
        value(ax[1], xk, max(vals) if vals else 0, ("%.1f" % m) if m < 10 else ("%.0f" % m), dy=4.5, weight="bold" if k == 3 else "normal")
ax[1].set_xticks(range(len(far)), list(far)); ax[1].set_ylim(0, 130); ax[1].set_yticks([0, 25, 50, 75, 100]); ax[1].set_yticklabels([])
ax[1].set_title("(b) Far goals"); ax[1].legend(loc="upper left", ncol=2, fontsize=7.5, labelspacing=0.3, columnspacing=1.0, bbox_to_anchor=(0.0, 1.03))
fig.savefig(os.path.join(FIG, "success.pdf")); plt.close(fig)

# ---------- Figure 2: the two properties, plain vs residual, per environment ----------
# Extra move: anchor_k_<env>.json, disp_k4_median / disp_k1_median (a real latent action scaled 4x vs unscaled).
# Forward share: fws_corr_dec9.json (diag_why, shift 0.25 of the way to a far real state, share kept after one step).
fws = json.load(open(os.path.join(DATA, "fws_corr_dec9.json")))
prop = {}
for env in ENVS:
    K = json.load(open(os.path.join(DATA, "anchor_k_%s.json" % env)))
    pts = {p["m"]: p for p in fws[env]["pts"]}
    row = {}
    for arm in ("l2o_fixed2", "l2o_fact_fixed2_resid"):
        ex, fw = [], []
        for s in SEEDS:
            m = PRE[env] + arm + s
            for k, v in K.items():
                if k.split("/")[-1] == m and v.get("disp_k1_median"):
                    ex.append(v["disp_k4_median"] / v["disp_k1_median"])
            if m in pts and pts[m]["fwd"] is not None:
                fw.append(pts[m]["fwd"])
        row[arm] = (ex, fw)
    prop[env] = row
json.dump(prop, open(os.path.join(DATA, "properties.json"), "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5), gridspec_kw={"wspace": 0.2})
for j, (idx, title, sub, ref) in enumerate([(0, "(a) Imagined move, oversized latent action", "x a real move (dashed line), at 4x the training size; lower is less wishful", 1.0),
                                            (1, "(b) Share of an off-data change kept", "after one predicted step; 1 = all of the change", None)]):
    for i, env in enumerate(ENVS):
        a = prop[env]["l2o_fixed2"][idx]; b = prop[env]["l2o_fact_fixed2_resid"][idx]
        if not a or not b:
            continue
        ma, mb = np.mean(a), np.mean(b); xa, xb = i - 0.17, i + 0.17
        ax[j].annotate("", xy=(xb, mb), xytext=(xa, ma), arrowprops=dict(arrowstyle="-", color=GREY, lw=1.3, shrinkA=5, shrinkB=5), zorder=1)
        ax[j].scatter([xa] * len(a), a, color=PLAIN, s=11, alpha=0.35, linewidth=0); ax[j].scatter([xb] * len(b), b, color=RESID, s=11, alpha=0.35, linewidth=0)
        ax[j].scatter([xa], [ma], color=PLAIN, s=62, zorder=3, edgecolor="white", linewidth=1.2, label="plain" if i == 0 else None)
        ax[j].scatter([xb], [mb], color=RESID, s=62, zorder=3, edgecolor="white", linewidth=1.2, label="residual" if i == 0 else None)
        up = mb > ma; off = 0.085 if j == 1 else 0.2
        ax[j].text(xa, ma + (-off if up else off), "%.2f" % ma, ha="center", va="center", fontsize=7.2, color=INK)
        ax[j].text(xb, mb + (off if up else -off), "%.2f" % mb, ha="center", va="center", fontsize=7.2, color=INK, weight="bold")
    if ref:
        ax[j].axhline(ref, color=MUTED, ls=(0, (4, 3)), lw=0.9, zorder=0)
    ax[j].set_xticks(range(len(ENVS)), [NAME[e] for e in ENVS]); ax[j].set_xlim(-0.6, len(ENVS) - 0.4); ax[j].tick_params(axis="x", labelsize=7.0)
    ax[j].set_title(title, pad=19); ax[j].text(0, 1.035, sub, transform=ax[j].transAxes, fontsize=7.2, color=MUTED, va="bottom")
ax[0].set_ylim(0, 3.0); ax[1].set_ylim(0, 1.12); ax[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax[0].legend(loc="upper center", ncol=2, bbox_to_anchor=(0.42, 1.0), columnspacing=1.2)
fig.savefig(os.path.join(FIG, "properties.pdf")); plt.close(fig)

# ---------- Figure 3: across models, each property vs success, coloured by whether the model has the copy ----------
fig, ax = plt.subplots(2, 4, figsize=(7.0, 4.0), sharey="col")
for c, env in enumerate(["ant", "fourroom", "pusht", "cube"]):
    for r, nm in enumerate(["extra", "fwd"]):
        q = [p for p in fws[env]["pts"] if p[nm] is not None]
        for p in q:
            copy = bool(p["fact"]) and p["mode"] != "noskip"
            ax[r, c].scatter(p[nm], p["succ"], s=7, color=RESID if copy else PLAIN, alpha=0.7)
        st = fws[env].get(nm)
        if st:
            ax[r, c].set_title("%s, n=%d\nrho %+.2f [%+.2f, %+.2f]" % (NAME[env], st["n"], st["rho"], st["ci"][0], st["ci"][1]), fontsize=6.5, loc="left")
        ax[r, c].set_xlabel("extra move (x real)" if nm == "extra" else "share kept", fontsize=7)
    ax[0, c].set_ylabel("tasks solved (%)" if c == 0 else "", fontsize=7)
    ax[1, c].set_ylabel("tasks solved (%)" if c == 0 else "", fontsize=7)
ax[0, 0].scatter([], [], color=RESID, s=7, label="has the copy"); ax[0, 0].scatter([], [], color=PLAIN, s=7, label="no copy")
ax[0, 0].legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "correlations.pdf")); plt.close(fig)

# ---------- Figure 4: causal tests, tasks solved, planner seed 42, mean over the 3 training seeds (deck convention) ----------
# Tags: wp = unchanged; idcut = residual with the identity gradient route blocked; erase = imagined states snapped to the
# nearest real state; idadd = plain with an identity gradient route added (values unchanged).
def tag(env, arm, t):
    vals, partial = [], False
    for s in SEEDS:
        d = os.path.join(R, "%s%s%s_fd2" % (PRE[env], arm, s))
        v, part = metric(os.path.join(d, t, "p42"))
        if v is None and t == "wp":  # unchanged planner: the standard run at planner seed 42 when no wp-tag run exists (as cem2_table.py)
            v, part = metric(os.path.join(d, "%sl2_seg" % (PRE[env] or "ant_"), "p42"))
        if v is not None:
            vals.append(v); partial |= part
    return vals, partial
caus = {}
for env in ["fourroom", "pusht", "cube"]:
    caus[env] = {"residual": tag(env, "l2o_fact_fixed2_resid", "wp"), "route blocked": tag(env, "l2o_fact_fixed2_resid", "idcut"),
                 "kept changes erased": tag(env, "l2o_fact_fixed2_resid", "erase"), "plain": tag(env, "l2o_fixed2", "wp"),
                 "plain + route": tag(env, "l2o_fixed2", "idadd")}
json.dump(caus, open(os.path.join(DATA, "causal.json"), "w"), indent=1)
ORDER = [("plain", PLAIN, None), ("plain + route", "white", PLAIN), ("residual", RESID, None),
         ("route blocked", "white", RESID), ("kept changes erased", "#BFD0F2", RESID)]
fig, ax = plt.subplots(figsize=(7.1, 2.6))
w = 0.165
for i, env in enumerate(caus):
    for k, (lab, fc, ec) in enumerate(ORDER):
        vals, part = caus[env][lab]
        xk = i + (k - 2) * w + (0.03 if k >= 2 else -0.03)
        if not vals or (env == "pusht" and lab == "kept changes erased"):
            ax.text(xk, 2, "n/c", ha="center", fontsize=7, color=GREY)
            continue  # Push-T erase: pool of 594 real states only, not comparable
        m = np.mean(vals); solid = ec is None
        ax.bar(xk, m, w * 0.86, color={"white": "white", "#BFD0F2": RESID_T}.get(fc, fc), edgecolor=ec or fc, linewidth=1.4,
               hatch="////" if lab == "kept changes erased" else None, label=lab if i == 0 else None)
        ax.scatter([xk] * len(vals), vals, color="white", edgecolor=INK, linewidth=0.6, s=9, zorder=3)
        value(ax, xk, max(vals), "%.0f%s" % (m, "*" if part else ""), dy=4.0, weight="bold" if solid else "normal")
ax.set_xticks(range(len(caus)), [NAME[e] for e in caus]); ax.set_ylim(0, 116); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("tasks solved (%)"); ax.tick_params(axis="x", labelsize=9)
ax.set_xlim(-0.55, len(caus) - 0.45)
ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.4)
fig.savefig(os.path.join(FIG, "causal.pdf")); plt.close(fig)

# ---------- Figure 5: single-level visual world models (no hierarchy), ordinary vs residual ----------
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
print(json.dumps({"far": {k: [(a, np.mean(v) if v else None) for a, _, v in rows] for k, rows in far.items()},
                  "causal": {e: {k: (round(float(np.mean(v)), 1) if v else None, len(v), p) for k, (v, p) in d.items()} for e, d in caus.items()},
                  "props": {e: {a: (round(float(np.mean(x)), 2) if x else None, round(float(np.mean(f)), 2) if f else None) for a, (x, f) in d.items()} for e, d in prop.items()}}, indent=0))
