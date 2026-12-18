"""Dec 10: success vs planning compute per episode, residual H-JEPA vs ID-WM (arXiv 2610.42146), Push-T goal distance 75 only.
Ours: measured from planning_compute.json (9 runs = 3 training x 3 planner seeds) x measured FLOP ratios (flops_pusht_resid.json).
ID-WM: derived from the paper's stated planner settings (Table 10, Sec. 6.10 vision: 25 DDIM steps); not measured."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "/scratch/js16012/hjepa_talks/cv_thu/compute"
f = json.load(open(f"{OUT}/flops_pusht_resid.json"))
L1, L2 = 33876.3, 587557.3                                          # predictor sample-steps per episode (fwd+bwd each), mean of 9 runs
r1 = f["level1"]["fwdbwd_flops_T3"] / f["level1"]["fwd_flops_T3"]; r2 = f["level2"]["fwdbwd_flops_T3"] / f["level2"]["fwd_flops_T3"]
ours_x = L1 * r1 + L2 * r2                                          # forward-pass equivalents
per_plan = 300 * 30 * 5 * 25 + 5 * 300 * 30 * 5                    # HL: CEM 300x30, 5 subgoals x 25 DDIM steps; LL: 5 x CEM 300x30 x H_lo 5
idwm_lo = (0.5 * 15 + 0.5 * 1) * per_plan                          # SR 0.50: failures use all 15 MPC iterations, successes at least 1
idwm_hi = 15 * per_plan
print(dict(r1=r1, r2=r2, ours_x=ours_x, per_plan=per_plan, idwm_lo=idwm_lo, idwm_hi=idwm_hi))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 15})
fig, ax = plt.subplots(figsize=(8, 5.4), facecolor="white"); ax.set_facecolor("white")
ax.errorbar([ours_x], [47.6], yerr=[[2.4], [2.4]], fmt="o", ms=11, color="#1f77b4", capsize=5, lw=1.6, zorder=3)
ax.annotate("Residual H-JEPA (ours)\n47.6%, 1.8e6 (measured)", (ours_x, 47.6), xytext=(12, -44), textcoords="offset points", color="#1f77b4", fontsize=14)
ax.errorbar([idwm_lo], [50.0], xerr=[[0], [idwm_hi - idwm_lo]], fmt="s", ms=10, color="#444444", capsize=5, lw=1.6, zorder=3)
ax.annotate("ID-WM (paper)\n50%, 1.1e7 to 2.0e7\n(derived from settings)", (idwm_lo, 50.0), xytext=(-40, 18), textcoords="offset points", color="#222222", fontsize=14)
ax.set_xscale("log"); ax.set_xlim(3e5, 1e8); ax.set_ylim(0, 100)
ax.set_xlabel("Planning compute per episode (world-model forward-pass equivalents, log scale)")
ax.set_ylabel("Success rate (%)")
ax.set_title("Push-T, goal 75 steps away (comparable settings, not the same tasks)", fontsize=15)
ax.grid(True, which="major", color="#dddddd", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT}/success_vs_compute_pusht.png", dpi=240, facecolor="white"); fig.savefig(f"{OUT}/success_vs_compute_pusht.pdf", facecolor="white")
