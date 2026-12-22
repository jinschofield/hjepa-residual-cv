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
PLAIN, RESID, NAVY, GREY, TEAL = "#C96A12", "#2E6BD9", "#14213D", "#8A94A0", "#138A7E"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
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

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(NEAR))
for i, (e, (a, b)) in enumerate(NEAR.items()):
    ax[0].plot([i - 0.15, i + 0.15], [a, b], color="#6B7480", lw=1.2, zorder=1)
    ax[0].scatter([i - 0.15], [a], color=PLAIN, s=28, zorder=2)
    ax[0].scatter([i + 0.15], [b], color=RESID, s=28, zorder=2)
    ax[0].text(i - 0.15, a - 9 if a <= b else a + 3, "%d" % a, ha="center", fontsize=7)
    ax[0].text(i + 0.15, b + 3 if a <= b else b - 9, "%d" % b, ha="center", fontsize=7)
ax[0].set_xticks(x, list(NEAR), fontsize=7.5); ax[0].set_ylim(0, 110); ax[0].set_ylabel("tasks solved (%)")
ax[0].set_title("(a) Standard goals: plain vs residual", fontsize=9, loc="left")
ax[0].scatter([], [], color=PLAIN, label="plain"); ax[0].scatter([], [], color=RESID, label="residual"); ax[0].legend(frameon=False, fontsize=7, loc="center right")
w = 0.2
for j, (env, rows) in enumerate(far.items()):
    for k, (lab, col, vals) in enumerate(rows):
        m = np.mean(vals) if vals else np.nan
        ax[1].bar(j + (k - 1.5) * w, m, w * 0.9, color=col, label=lab if j == 0 else None)
        ax[1].scatter([j + (k - 1.5) * w] * len(vals), vals, color="k", s=4, zorder=3)
        ax[1].text(j + (k - 1.5) * w, (m if m == m else 0) + 3, ("%.1f" % m) if m < 10 else ("%.0f" % m), ha="center", fontsize=6.5)
ax[1].set_xticks(range(len(far)), list(far)); ax[1].set_ylim(0, 100)
ax[1].set_title("(b) Far goals (training seed 42)", fontsize=9, loc="left")
ax[1].legend(frameon=False, fontsize=6, loc="upper right", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "success.pdf")); plt.close(fig)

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

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
for j, (idx, title, ref) in enumerate([(0, "(a) Move for a latent action at 4x its training size\n(x a real move; lower = less wishful)", 1.0),
                                       (1, "(b) Share of a small change kept after one step\n(1 = all of it)", None)]):
    for i, env in enumerate(ENVS):
        a = prop[env]["l2o_fixed2"][idx]; b = prop[env]["l2o_fact_fixed2_resid"][idx]
        if not a or not b:
            continue
        ma, mb = np.mean(a), np.mean(b)
        ax[j].plot([i - 0.15, i + 0.15], [ma, mb], color="#6B7480", lw=1.2, zorder=1)
        ax[j].scatter([i - 0.15] * len(a), a, color=PLAIN, s=10, alpha=0.6); ax[j].scatter([i + 0.15] * len(b), b, color=RESID, s=10, alpha=0.6)
        ax[j].scatter([i - 0.15], [ma], color=PLAIN, s=30, zorder=2); ax[j].scatter([i + 0.15], [mb], color=RESID, s=30, zorder=2)
    if ref:
        ax[j].axhline(ref, color=GREY, ls="--", lw=0.8)
    ax[j].set_xticks(range(len(ENVS)), [NAME[e] for e in ENVS]); ax[j].set_title(title, fontsize=8.5, loc="left")
ax[1].set_ylim(0, 1.05)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "properties.pdf")); plt.close(fig)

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
fig, ax = plt.subplots(figsize=(7.0, 2.2))
w = 0.16
for i, env in enumerate(caus):
    for k, (lab, fc, ec) in enumerate(ORDER):
        vals, part = caus[env][lab]
        xk = i + (k - 2) * w
        if not vals or (env == "pusht" and lab == "kept changes erased"):
            ax.text(xk, 2, "n/c", ha="center", fontsize=6, color=GREY)
            continue  # Push-T erase: pool of 594 real states only, not comparable
        m = np.mean(vals)
        ax.bar(xk, m, w * 0.9, color=fc, edgecolor=ec or fc, linewidth=1.3, label=lab if i == 0 else None)
        ax.scatter([xk] * len(vals), vals, color="k", s=4, zorder=3)
        ax.text(xk, m + 3, "%.0f%s" % (m, "*" if part else ""), ha="center", fontsize=6.5)
ax.set_xticks(range(len(caus)), [NAME[e] for e in caus]); ax.set_ylim(0, 112); ax.set_ylabel("tasks solved (%)")
ax.legend(frameon=False, fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18))
fig.tight_layout(); fig.savefig(os.path.join(FIG, "causal.pdf")); plt.close(fig)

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
