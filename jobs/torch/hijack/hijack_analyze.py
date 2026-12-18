"""Dec 9 hijack analysis. Usage: hijack_analyze.py <out_dir> [tag]
Reads runs/<arm>/tNN/{hijack.pt, steplog.pt, wplog/*.pt, chunks/*.json} for the plain and residual arms (and the plain snapped-execution arm if present).
Per plan: (1) promised vs achieved progress over the executed first segment (position read-out, geodesic; and latent squared distance);
(2) planned z: nearest-real distance / median real-vs-real nn distance, share above the real-vs-real 95th pct, standardised norm, share at the clip box;
(3) imagined cost of the chosen plan vs the snapped plan and K real-z plans. Groups: the arm's own outcome in this run (failed / solved)."""
import os, sys, glob, json, numpy as np, torch
sys.path.insert(0, "/scratch/js16012/hjepa_vision_demo")
R = "/scratch/js16012/tmp/bypass/hijack/runs"; OUT = sys.argv[1]; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
os.makedirs(OUT, exist_ok=True)
sys.argv = ["x", "--single", "x", "x", "0"]                    # import the maze geometry helpers from failure_scan without running its main part
src = open("/scratch/js16012/hjepa_vision_demo/failure_scan.py").read().split("pr = torch.load(probe_p")[0]
G = {}; exec(compile(src, "failure_scan_geom", "exec"), G)
field, geo = G["field"], G["geo"]
K_ = "/scratch/js16012/hjepa_home/ckpts/ant"
ARMS = {"plain": "l2o_fixed2_fd2", "residual": "l2o_fact_fixed2_resid_fd2", "plain_snapexec": "l2o_fixed2_fd2_snap"}


def probe(arm):
    pr = torch.load(f"{K_}/{arm.replace('_snap', '')}/seed42/pos_probe.pt", weights_only=False); Wm, mu, sd = [torch.as_tensor(pr[k]).float() for k in ("W", "mu", "sd")]
    def xy(lat):
        z = (torch.as_tensor(lat).float().reshape(-1, mu.numel()) - mu) / sd
        return (torch.cat([z, torch.ones(len(z), 1)], 1) @ Wm).numpy().astype(np.float64)
    return xy


def task_data(d, xy):
    hj = torch.load(f"{d}/hijack.pt", weights_only=False)
    S = torch.load(f"{d}/steplog.pt", weights_only=False)
    wl = torch.load(sorted(glob.glob(f"{d}/wplog/*.pt"))[-1], weights_only=False)
    cj = sorted(glob.glob(f"{d}/chunks/*.json")); succ = bool(json.load(open(cj[-1]))["episode_successes"][0]) if cj else None
    if succ is None: succ = any(s.get("terminated", 0) > 0 for s in S)
    goal = np.asarray(S[0]["goal_xy"], dtype=np.float64).reshape(-1)[:2]; D = field(goal)
    pos = lambda t: np.asarray(S[max(min(t, len(S)) - 1, 0)]["qpos"], dtype=np.float64).reshape(-1)[:2]
    P = hj["plans"]; n = min(len(P), len(wl)); rows = []
    for i in range(n):
        p, w = P[i], wl[i]; t0 = int(w["steps_taken"]); t1 = int(wl[i + 1]["steps_taken"]) if i + 1 < len(wl) else len(S)
        pc = p["pred_chosen"]; ps = p["pred_snapped"]; ctx = pc.shape[0] - p["T"]
        g = w["g"].reshape(-1).float(); o = w["o"].reshape(-1).float(); o_next = wl[i + 1]["o"].reshape(-1).float() if i + 1 < len(wl) else None
        im0, im1, imE = xy(pc[ctx - 1]), xy(pc[ctx]), xy(pc[-1])
        here, nxt = pos(t0), pos(t1)
        lat = lambda a: float(((a - g) ** 2).mean())
        rows.append(dict(task=None, succ=succ,
                         prom_pos=geo(D, im0[0]) - geo(D, im1[0]), ach_pos=geo(D, here) - geo(D, nxt),
                         prom_pos_plan=geo(D, im0[0]) - geo(D, imE[0]),
                         prom_lat=lat(pc[ctx - 1].reshape(-1)) - lat(pc[ctx].reshape(-1)), ach_lat=(lat(o) - lat(o_next)) if o_next is not None else np.nan,
                         nn=p["nn_dist"].numpy(), z=p["chosen"].numpy(),
                         c_ch=p["cost_chosen"], c_sn=p["cost_snapped"], c_rand=p["cost_rand"].numpy(),
                         snap_end_geo=geo(D, xy(ps[-1])[0]), ch_end_geo=geo(D, imE[0]), amb=float(((pc[ctx].reshape(-1) - o) ** 2).mean()), miss=float(((o_next - pc[ctx].reshape(-1)) ** 2).mean()) if o_next is not None else np.nan, sat=float((p['chosen'].abs() > 0.95).float().mean()), probe_err=float(np.linalg.norm(im0[0] - here))))
    return rows, hj["ref"], succ


def summarise(rows, ref):
    rr = ref["rr_nn"].numpy(); med, p95 = float(np.median(rr)), float(np.percentile(rr, 95))
    q = ref["queue"].numpy(); mu, sd = q.mean(0), q.std(0) + 1e-8; qn = np.median(np.sqrt((((q - mu) / sd) ** 2).mean(1)))
    lo, hi = [b.numpy() for b in ref["box"]]
    nn = np.concatenate([r["nn"] for r in rows]); Z = np.concatenate([r["z"] for r in rows])
    zn = np.sqrt((((Z - mu) / sd) ** 2).mean(1)) / qn
    eps = 1e-3 * (hi - lo); atbox = ((Z <= lo + eps) | (Z >= hi - eps)).any(1)
    off_plan = np.array([(r["nn"] > p95).any() for r in rows])
    rng = np.random.default_rng(0); qt = torch.as_tensor(q)
    U = rng.uniform(lo, hi, size=(20000, q.shape[1])); Gs = rng.multivariate_normal(q.mean(0), np.cov(q.T), size=20000)
    nn_of = lambda X: torch.cdist(torch.as_tensor(X).float(), qt.float()).min(1).values.numpy()
    ref_box, ref_gauss = float(np.median(nn_of(U)) / med), float(np.median(nn_of(Gs)) / med)
    best_real = np.array([min(r["c_sn"], r["c_rand"].min()) for r in rows]); cch = np.array([r["c_ch"] for r in rows]); csn = np.array([r["c_sn"] for r in rows])
    win = cch < best_real
    pp = np.array([r["prom_pos"] for r in rows]); ap = np.array([r["ach_pos"] for r in rows]); pl = np.array([r["prom_lat"] for r in rows]); al = np.array([r["ach_lat"] for r in rows])
    ok = np.isfinite(al)
    rk = lambda x: np.argsort(np.argsort(x)).astype(float)
    sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 3 else float("nan")
    nn_plan = np.array([np.median(r["nn"]) for r in rows]) / med; nn_first = np.array([r["nn"][0] for r in rows]) / med
    adv = np.log(best_real / np.maximum(cch, 1e-12)); qhi = nn_plan >= np.quantile(nn_plan, 0.75); qlo = nn_plan <= np.quantile(nn_plan, 0.25)
    amb = np.array([r["amb"] for r in rows]); miss = np.array([r["miss"] for r in rows]); okm = np.isfinite(miss)
    link = dict(spearman_nnplan_vs_achieved_pos=sp(nn_plan, ap), spearman_nnfirst_vs_achieved_pos=sp(nn_first, ap), spearman_costadv_vs_achieved_pos=sp(adv, ap),
                spearman_nnplan_vs_shortfall_pos=sp(nn_plan, pp - ap), achieved_pos_mean_top_quartile_nn=float(ap[qhi].mean()), achieved_pos_mean_bottom_quartile_nn=float(ap[qlo].mean()))
    return dict(n_plans=len(rows), n_z=len(nn), link=link, nn_over_queue_nn_meanmean=float(nn.mean() / rr.mean()), z_norm_std_units_mean=float(np.sqrt((((Z - mu) / sd) ** 2).mean(1)).mean()),
                real_z_norm_std_units_mean=float(np.sqrt((((q - mu) / sd) ** 2).mean(1)).mean()), sat_frac_abs_gt_0p95=float((np.abs(Z) > 0.95).mean()), real_sat_frac=float((np.abs(q) > 0.95).mean()),
                realisation_ratio=float(miss[okm].mean() / amb[okm].mean()), ratio_pos_median_ach_gt5cm=float(np.median(pp[ap > 0.05] / ap[ap > 0.05])) if (ap > 0.05).any() else float('nan'), share_plans_ach_le0=float((ap <= 0).mean()), n_tasks_pooled=None, probe_err_median_m=float(np.median([r['probe_err'] for r in rows])),
                promised_pos_mean=float(pp.mean()), achieved_pos_mean=float(ap.mean()), ratio_pos=float(pp.sum() / ap.sum()) if ap.sum() != 0 else float("nan"),
                promised_lat_mean=float(pl[ok].mean()), achieved_lat_mean=float(al[ok].mean()), ratio_lat=float(pl[ok].sum() / al[ok].sum()),
                share_plans_promise_gt_2x=float((pp > 2 * np.maximum(ap, 0) + 1e-9).mean()),
                nn_ratio_median=float(np.median(nn) / med), nn_ratio_mean=float(nn.mean() / med), share_z_off=float((nn > p95).mean()), rr_p95_over_med=p95 / med, ref_uniform_in_box_nn_ratio=ref_box, ref_gaussian_fit_nn_ratio=ref_gauss, queue_std_over_rr_med=float(np.linalg.norm(q.std(0)) / med),
                share_plans_any_off=float(off_plan.mean()), znorm_ratio_median=float(np.median(zn)), share_z_at_box=float(atbox.mean()),
                share_chosen_beats_all_real=float(win.mean()), share_off_and_wins=float((win & off_plan).mean()),
                share_chosen_beats_snapped=float((cch < csn).mean()), cost_snapped_over_chosen_median=float(np.median(csn / np.maximum(cch, 1e-12))),
                cost_bestreal_over_chosen_median=float(np.median(best_real / np.maximum(cch, 1e-12))),
                snapped_end_geo_minus_chosen_median=float(np.median([r["snap_end_geo"] - r["ch_end_geo"] for r in rows])))


res, per_task = {}, {}
for name, arm in ARMS.items():
    dirs = sorted(glob.glob(f"{R}/{arm}/t*")); xy = probe(arm); groups = {"failed": [], "solved": []}; refs = None; per_task[name] = {}
    for d in dirs:
        if not os.path.exists(f"{d}/hijack.pt") or not glob.glob(f"{d}/chunks/*.json"): continue
        try: rows, ref, succ = task_data(d, xy)
        except Exception as e: print("skip", d, repr(e)); continue
        if not rows: continue
        refs = ref; groups["solved" if succ else "failed"] += rows; per_task[name][int(d[-2:])] = dict(succ=succ, n=len(rows), win=float(np.mean([r["c_ch"] < min(r["c_sn"], r["c_rand"].min()) for r in rows])),
                                                                                                         nn=float(np.median(np.concatenate([r["nn"] for r in rows])) / float(ref["rr_nn"].median())), prom=float(np.sum([r["prom_pos"] for r in rows])), ach=float(np.sum([r["ach_pos"] for r in rows])))
    if refs is None: continue
    res[name] = {gname: dict(n_tasks=sum(1 for t in per_task[name].values() if t["succ"] == (gname == "solved")), **summarise(rows, refs)) for gname, rows in groups.items() if rows}
    res[name]["all"] = summarise(groups["failed"] + groups["solved"], refs)
    res[name]["queue_n"] = refs["n"]; res[name]["rr_nn_median"] = float(refs["rr_nn"].median())
    print(name, json.dumps(res[name], indent=1), flush=True)
json.dump(dict(summary=res, per_task=per_task), open(f"{OUT}/hijack_summary{TAG}.json", "w"), indent=1)

# table
L = ["| model | outcome | tasks | plans | promised/achieved (pos) | promised/achieved (latent) | z nn-dist / real-real median | share z off-data (> real p95) | plans with an off-data z | chosen beats all realistic | off-data and wins | snapped/chosen cost |", "|" + "---|" * 12]
for name in res:
    for gname in ("failed", "solved"):
        s = res[name].get(gname)
        if s: L.append(f"| {name} | {gname} | {s['n_tasks']} | {s['n_plans']} | {s['ratio_pos']:.2f} | {s['ratio_lat']:.2f} | {s['nn_ratio_median']:.2f} | {100 * s['share_z_off']:.0f}% | {100 * s['share_plans_any_off']:.0f}% | {100 * s['share_chosen_beats_all_real']:.0f}% | {100 * s['share_off_and_wins']:.0f}% | {s['cost_snapped_over_chosen_median']:.2f} |")
open(f"{OUT}/hijack_table{TAG}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

# charts
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OR, BL, INK, MUT, BG, GRID = "#C96A12", "#2E6BD9", "#14213D", "#5B6573", "#FAFAF7", "#E3E6EA"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 26, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
def bars(key, ylabel, fname, fmt, ref_line=None, ref_label=None, pct=False):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    x = np.arange(2); w = 0.36
    for j, (name, col, lab) in enumerate((("plain", OR, "Plain"), ("residual", BL, "Residual"))):
        if name not in res: continue
        v = [res[name].get(gname, {}).get(key, np.nan) * (100 if pct else 1) for gname in ("failed", "solved")]
        b = ax.bar(x + (j - 0.5) * (w + 0.02), v, w, color=col, label=lab, zorder=3)
        for xi, vi in zip(x + (j - 0.5) * (w + 0.02), v):
            if np.isfinite(vi): ax.text(xi, vi + (0.01 * ax.get_ylim()[1] if vi >= 0 else 0), fmt.format(vi), ha="center", va="bottom", fontsize=26, color=INK)
    if ref_line is not None:
        ax.axhline(ref_line, color=MUT, lw=2, ls="--", zorder=2); ax.text(1.62, ref_line, ref_label, ha="right", va="bottom", fontsize=22, color=MUT)
    ax.set_xticks(x); ax.set_xticklabels(["Failed tasks", "Solved tasks"], fontsize=28); ax.set_ylabel(ylabel, fontsize=26)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(MUT)
    ax.yaxis.grid(True, color=GRID, lw=1.5, zorder=0); ax.legend(frameon=False, fontsize=26, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}{TAG}.png", facecolor=BG); fig.savefig(f"{OUT}/{fname}{TAG}.pdf", facecolor=BG); plt.close(fig)
bars("ratio_pos", "Imagined / real progress per plan", "hijack1_promised_vs_achieved", "{:.1f}x", 1.0, "promise kept")
bars("nn_ratio_median", "Planned z: distance to nearest\nreal z (x real-real median)", "hijack2_offdata_distance", "{:.1f}x", 1.0, "real z")
bars("share_chosen_beats_all_real", "Plans where the chosen z beat\nevery real-z plan (%)", "hijack3_offdata_wins_cost", "{:.0f}%", pct=True)
print("charts ->", OUT)
