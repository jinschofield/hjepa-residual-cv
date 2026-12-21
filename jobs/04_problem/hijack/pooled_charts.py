"""Pooled (all tasks) plain vs residual charts and table from hijack_summary<TAG>.json and forget_summary<TAG>.json. No torch.
Usage: pooled_charts.py <dir> <tag>"""
import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, TAG = sys.argv[1], sys.argv[2]
H = json.load(open(f"{D}/hijack_summary{TAG}.json"))["summary"]; F = json.load(open(f"{D}/forget_summary{TAG}.json")); F = F.get("summary", F)
OR, BL, INK, MUT, BG, GRID = "#C96A12", "#2E6BD9", "#14213D", "#5B6573", "#FAFAF7", "#E3E6EA"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 26, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
ARMS = (("plain", OR, "Plain"), ("residual", BL, "Residual"))
ntask = lambda m: sum(H[m][g]["n_tasks"] for g in ("failed", "solved") if g in H[m])
V = {m: dict(n_tasks=ntask(m), n_plans=H[m]["all"]["n_plans"], success=F[m]["all"]["success_rate"],
             track=F[m]["all"]["track_ratio_median"], flip=F[m]["all"]["share_consec_cos_neg"], eff=F[m]["all"]["path_efficiency"],
             pa_sum=H[m]["all"]["ratio_pos"], pa_med=H[m]["all"].get("ratio_pos_median_ach_gt5cm", float("nan")), ach_le0=H[m]["all"].get("share_plans_ach_le0", float("nan")),
             off=H[m]["all"]["share_z_off"], nn_med=H[m]["all"]["nn_ratio_median"], nn_mm=H[m]["all"]["nn_over_queue_nn_meanmean"],
             wins=H[m]["all"]["share_chosen_beats_all_real"], cost_ratio=H[m]["all"]["cost_bestreal_over_chosen_median"],
             ref_box=H[m]["all"]["ref_uniform_in_box_nn_ratio"], ref_gauss=H[m]["all"]["ref_gaussian_fit_nn_ratio"]) for m in ("plain", "residual") if m in H}
json.dump(V, open(f"{D}/pooled{TAG}.json", "w"), indent=1)
rows = [("tasks / plans", lambda v: f"{v['n_tasks']} / {v['n_plans']}"), ("success", lambda v: f"{v['success']:.0%}"),
        ("1. plan tracks reality (median)", lambda v: f"{v['track']:.2f}"), ("2. replans flipping direction (cos<0)", lambda v: f"{v['flip']:.0%}"),
        ("3. promised/achieved: sum ratio; median (plans with >5 cm real progress); plans with no real progress", lambda v: f"{v['pa_sum']:.2f}x / {v['pa_med']:.2f}x / {v['ach_le0']:.0%}"),
        ("4. planned z beyond real-real p95; median nn ratio; mean/mean (Oct. def.)", lambda v: f"{v['off']:.0%} / {v['nn_med']:.1f}x / {v['nn_mm']:.1f}x"),
        ("5. chosen plan beats every realistic plan; median best-real/chosen cost", lambda v: f"{v['wins']:.0%} / {v['cost_ratio']:.2f}"),
        ("6. path efficiency (mean over tasks)", lambda v: f"{v['eff']:.2f}"),
        ("ref: nn ratio of uniform-in-box / Gaussian-fit samples", lambda v: f"{v['ref_box']:.1f}x / {v['ref_gauss']:.1f}x")]
L = ["| measure (pooled, all tasks) | plain | residual |", "|---|---|---|"] + [f"| {n} | {f(V['plain'])} | {f(V['residual'])} |" for n, f in rows]
if "plain_sweep" in F:
    s = F["plain_sweep"]["all"]; L.append(f"\nPlain valid sweep ({s['n_tasks']} tasks): tracks {s['track_ratio_median']:.2f}, flips {s['share_consec_cos_neg']:.0%}, path efficiency {s['path_efficiency']:.2f}, success {s['success_rate']:.0%}.")
if "plain_snapexec" in H:
    s = H["plain_snapexec"]; n = sum(s[g]["n_tasks"] for g in ("failed", "solved") if g in s); k = s.get("solved", {}).get("n_tasks", 0)
    L.append(f"Plain with every planned z snapped to its nearest real z before execution: {k}/{n} solved (plain unsnapped: {round(V['plain']['success'] * V['plain']['n_tasks'])}/{V['plain']['n_tasks']}).")
open(f"{D}/pooled_table{TAG}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


def chart(items, ylabel, fname, fmt, ref=None, ref_label=None, ymax=None):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    x = np.arange(len(items)); w = 0.36 if len(items) > 1 else 0.3; allv = []
    for j, (m, col, lab) in enumerate(ARMS):
        v = [it[1](V[m]) for it in items]; allv += v
        ax.bar(x + (j - 0.5) * (w + 0.02), v, w, color=col, label=lab, zorder=3)
    top = ymax or max(max(allv), ref or 0) * 1.2; ax.set_ylim(0, top)
    for j, (m, col, lab) in enumerate(ARMS):
        for xi, it in zip(x + (j - 0.5) * (w + 0.02), items):
            vi = it[1](V[m]); ax.text(xi, vi + 0.015 * top, fmt.format(vi), ha="center", va="bottom", fontsize=26, color=INK)
    if ref is not None:
        ax.axhline(ref, color=MUT, lw=2, ls="--", zorder=2, label=ref_label)
    if len(items) == 1: ax.set_xlim(-0.9, 0.9)
    ax.set_xticks(x); ax.set_xticklabels([it[0] for it in items], fontsize=24); ax.set_ylabel(ylabel, fontsize=26)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(MUT)
    ax.yaxis.grid(True, color=GRID, lw=1.5, zorder=0); ax.legend(frameon=False, fontsize=24, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(); fig.savefig(f"{D}/{fname}.png", facecolor=BG); fig.savefig(f"{D}/{fname}.pdf", facecolor=BG); plt.close(fig)


chart([("Planned z\noff the data", lambda v: 100 * v["off"]), ("Off-data plan wins\nthe imagined cost", lambda v: 100 * v["wins"]), ("Replans that\nflip direction", lambda v: 100 * v["flip"])],
      "Share (%)", "pooled1_hijack_shares", "{:.0f}%", ymax=115)
chart([("Planned z: distance to nearest real z", lambda v: v["nn_med"])], "x real-real nearest-neighbour\nspacing (median)", "pooled2_offdata_distance", "{:.0f}x",
      ref=V["plain"]["ref_box"], ref_label=f"random point in box ({V['plain']['ref_box']:.0f}x)")
chart([("Plan tracks\nthe real move", lambda v: v["track"]), ("Path efficiency", lambda v: v["eff"])], "Ratio (1 = ideal)", "pooled3_tracking_efficiency", "{:.2f}", ref=1.0, ref_label="ideal")
chart([("Imagined / real progress per plan", lambda v: v["pa_sum"])], "Ratio (1 = promise kept)", "pooled4_promised_vs_achieved", "{:.1f}x", ref=1.0, ref_label="kept")
print("pooled charts ->", D)
