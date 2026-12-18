"""Dec 10: table, verdict and slide figure for collapse_dec10.py (rules in collapse_prediction_dec10.md).
usage: collapse_dec10_table.py [--fig]     reads collapse_dec10_<env>_{l1,up}.json; figure -> /scratch/js16012/hjepa_talks/cv_thu/collapse/"""
import json, os, sys, numpy as np
D = "/scratch/js16012/tmp/bypass"; ENVS = ["fourroom", "ant", "pusht", "cube", "scene"]; COUNT = ["fourroom", "ant", "pusht", "cube"]
NAME = {"fourroom": "FourRoom", "ant": "AntMaze", "pusht": "Push-T", "cube": "Cube", "scene": "Scene"}
R = {}
for e in ENVS:
    for p in ("l1", "up"):
        f = f"{D}/collapse_dec10_{e}_{p}.json"
        if os.path.exists(f): R.setdefault(e, {}).update(json.load(open(f)))

def cell(e, lev, model):
    """median over training seeds of the six table numbers (+ extras); None if absent."""
    d = R.get(e, {}); ks = {"L1": [f"L1/{model}"], "L2": [k for k in d if k.startswith(f"L2/{model}/")], "L2T": [f"L2T/{model}"], "L3T": [f"L3T/{model}"]}[lev]
    rs = [d[k] for k in ks if k in d]
    if not rs: return None
    g = lambda fn: float(np.median([fn(r) for r in rs])) if all(fn(r) is not None for r in rs) else None
    return {"n": len(rs), "pr": g(lambda r: r["A"]["spec"]["pr"]), "dim": rs[0]["A"]["spec"]["dim"], "erank": g(lambda r: r["A"]["spec"]["erank"]), "probe": g(lambda r: r["A"]["probe_r2"]),
            "dist": g(lambda r: r["A"]["distinct_finest"]), "keep": g(lambda r: r["B"]["keep_0.1"]), "keep25": g(lambda r: r["B"]["keep_0.25"]), "jac": g(lambda r: r["B"]["jac_ratio_data"]),
            "jac_noid": g(lambda r: r["B"]["jac_ratio_data_minus_id"]), "gain": g(lambda r: r["B"]["jac_gain_data"]), "fd": g(lambda r: r["B"]["fd_ratio"]), "r2a": g(lambda r: r["B"]["r2_a_pred"]),
            "r2sa": g(lambda r: r["B"]["r2_sa_pred"]), "r2a_true": g(lambda r: r["B"]["r2_a_true"]), "mlp_a": g(lambda r: r["B"]["mlp_r2_a_pred"]), "r2a_chg": g(lambda r: r["B"]["r2_a_pred_change"]),
            "c2": g(lambda r: r["C"]["move_2"]), "c4": g(lambda r: r["C"]["move_4"]), "err": g(lambda r: r["sanity"]["rel_err"]), "cos": g(lambda r: r["sanity"]["cos_change"])}

f2 = lambda v: "   -" if v is None else "%5.2f" % v
print("level model env       n | A PR/dim   erank probeR2 dist | B keep.1 keep.25 jacratio (no-id) gain | R2a(pred) R2sa  R2a(true) mlpA R2a(chg) | C move2 move4 | sane err cos")
rows = []
for lev, lab in (("L1", "L1"), ("L2", "L2"), ("L2T", "L2*"), ("L3T", "L3*")):
    for model in ("plain", "resid"):
        for e in ENVS:
            c = cell(e, lev, model)
            if c is None: continue
            rows.append((lab, model, e, c))
            print("%-4s %-5s %-9s %d | %5.1f/%-3d %5.1f %s %s | %s %s %s (%s) %s | %s %s %s %s %s | %s %s | %s %s" % (lab, model, e, c["n"], c["pr"], c["dim"], c["erank"], f2(c["probe"]), f2(c["dist"]), f2(c["keep"]), f2(c["keep25"]),
                  f2(c["jac"]), f2(c["jac_noid"]), f2(c["gain"]), f2(c["r2a"]), f2(c["r2sa"]), f2(c["r2a_true"]), f2(c["mlp_a"]), f2(c["r2a_chg"]), f2(c["c2"]), f2(c["c4"]), f2(c["err"]), f2(c["cos"])))
print("L2* / L3* = levels 2 and 3 of the three-level model l3_fixed2 (seed 42, plain only).")

def ok(x): return x is not None
P1 = {}; P2 = {}; P3 = {}
for e in COUNT:
    a1, a2, r2 = cell(e, "L1", "plain"), cell(e, "L2", "plain"), cell(e, "L2", "resid")
    if a1 and a2: P1[e] = (a2["keep"] <= 0.5 * a1["keep"]) and (a2["r2a"] >= a1["r2a"] + 0.20); print(f"P1 {e}: keep L1 {a1['keep']:.2f} L2 {a2['keep']:.2f} | R2a L1 {a1['r2a']:.2f} L2 {a2['r2a']:.2f} -> {P1[e]}")
    if a1 and a2 and ok(a1["probe"]) and ok(a2["probe"]):
        dA = 1 - a2["probe"] / a1["probe"]; dB = 1 - a2["keep"] / a1["keep"]; P2[e] = (dA < dB) and a2["probe"] >= 0.5
        print(f"P2 {e}: probe L1 {a1['probe']:.2f} L2 {a2['probe']:.2f} (drop {dA:.2f}) vs keep drop {dB:.2f} -> {P2[e]}")
    if a2 and r2: P3[e] = (r2["keep"] >= 0.7) and (r2["keep"] >= 2 * a2["keep"]) and (r2["r2a"] <= a2["r2a"] - 0.20); print(f"P3 {e}: keep resid {r2['keep']:.2f} plain {a2['keep']:.2f} | R2a resid {r2['r2a']:.2f} plain {a2['r2a']:.2f} -> {P3[e]}")
for e in COUNT:
    a, b = cell(e, "L2T", "plain"), cell(e, "L3T", "plain")
    if a and b: print(f"P4 {e}: three-level keep L2 {a['keep']:.2f} L3 {b['keep']:.2f} -> {b['keep'] <= a['keep']} | R2a L2 {a['r2a']:.2f} L3 {b['r2a']:.2f}")
h = lambda P: (sum(P.values()), len(P), sum(P.values()) >= 3)
p1, p2, p3 = h(P1), h(P2), h(P3); print("P1 %d/%d %s | P2 %d/%d %s | P3 %d/%d %s" % (*p1, *p2, *p3))
print("VERDICT:", "PASS" if (p1[2] and p2[2] and p3[2]) else ("PARTIAL" if (p1[2] and p3[2]) else "FAIL"))

if "--fig" in sys.argv:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = "/scratch/js16012/hjepa_talks/cv_thu/collapse"; os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    COL = {"plain": "#257de0", "resid": "#f47230"}; LAB = {"plain": "Plain: next = f(s, a)", "resid": "Residual: next = s + f(s, a)"}
    levels = [("L1", "Level 1\n(real actions)"), ("L2", "Level 2\n(latent actions)"), ("L3T", "Level 3\n(3-level model)")]
    for variant, (key2, title2, fname) in {"main": ("gain", "State gain of the predictor (1 = copies a state change)\n(data-scaled Jacobian, post hoc)", "collapse_levels"),
                                              "spec": ("r2a", "Next state predictable from the action alone\n(ridge R², predictor output)", "collapse_levels_actiononly")}.items():
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
        for ax, key, title in ((axs[0], "keep", "Progress kept after one step\n(share of a small state shift that survives)"), (axs[1], key2, title2)):
            for li, (lev, _) in enumerate(levels):
                for mi, model in enumerate(("plain", "resid")):
                    vals = [cell(e, lev, model)[key] for e in COUNT if cell(e, lev, model) is not None]
                    if not vals: continue
                    x = li + (mi - 0.5) * 0.36
                    ax.bar(x, np.median(vals), 0.34, color=COL[model], label=LAB[model] if li == 0 else None, zorder=2)
                    ax.scatter(x + np.linspace(-0.09, 0.09, len(vals)), vals, s=14, color="#191919", zorder=3, alpha=0.75)
            ax.set_xticks(range(len(levels))); ax.set_xticklabels([l for _, l in levels]); ax.set_ylim(0, 1.25 if key == "gain" else 1.05); ax.set_title(title, fontsize=12.5)
            ax.yaxis.grid(True, color="#e6e6e6", zorder=0); ax.tick_params(axis="x", length=0)
        fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2, fontsize=11, bbox_to_anchor=(0.5, -0.09))
        fig.text(0.5, -0.13, "Bars: median over FourRoom, AntMaze, Push-T, Cube (3 training seeds at level 2); dots: one environment each. No residual level 3 exists.", ha="center", fontsize=9.5, color="#666666")
        fig.tight_layout(); fig.savefig(f"{out}/{fname}.pdf", bbox_inches="tight"); fig.savefig(f"{out}/{fname}.png", dpi=200, bbox_inches="tight"); print("saved", out, fname)
