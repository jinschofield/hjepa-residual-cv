"""Dec 9: is progress forgotten during actual planning? Usage: forget_analyze.py <out_dir> [tag]
Sources: hijack runs (plain, residual) and the plain 50-task valid sweep (hjepa_vision_demo/runs/sweep_valid). One process per task everywhere.
(a) real path: efficiency = geodesic progress / path length; revisit share = steps in a maze cell entered before and left since;
    heading reversals per 100 steps (10-step displacement windows, cos < -0.5); progress per step (geodesic, m).
(b) straight vs turn: per step, the shortest maze-cell path to the goal from the current cell; 'turn' if its direction changes within
    the first two cell moves, else 'straight' (goal cell itself excluded); progress per step over the next 10 steps per class.
(c) plan tracking: between consecutive replans, projection of the first imagined waypoint's read-out move on the real move / |real move|^2
    (1 = the plan moves with the agent, 0 = it stays put), and cosine of consecutive plans' first imagined moves (w1 - o).
(d) within-plan backtracking E (failure_scan): some imagined state >= 2 m geodesic farther from the goal than an earlier one; W: imagined move >= 0.5 m inside a wall."""
import os, sys, glob, json, numpy as np, torch
from collections import deque
OUT = sys.argv[1]; TAG = sys.argv[2] if len(sys.argv) > 2 else ""; os.makedirs(OUT, exist_ok=True)
sys.argv = ["x", "--single", "x", "x", "0"]
src = open("/scratch/js16012/hjepa_vision_demo/failure_scan.py").read().split("pr = torch.load(probe_p")[0]
G = {}; exec(compile(src, "failure_scan_geom", "exec"), G)
field, geo, cell, MM, move_depth = G["field"], G["geo"], G["cell"], G["MM"], G["move_depth"]
K_ = "/scratch/js16012/hjepa_home/ckpts/ant"; HR = "/scratch/js16012/tmp/bypass/hijack/runs"
SRC = {"plain": (f"{HR}/l2o_fixed2_fd2", "l2o_fixed2_fd2"), "residual": (f"{HR}/l2o_fact_fixed2_resid_fd2", "l2o_fact_fixed2_resid_fd2"),
       "plain_sweep": ("/scratch/js16012/hjepa_vision_demo/runs/sweep_valid", "l2o_fixed2_fd2")}


def probe(arm):
    pr = torch.load(f"{K_}/{arm}/seed42/pos_probe.pt", weights_only=False); Wm, mu, sd = [torch.as_tensor(pr[k]).float() for k in ("W", "mu", "sd")]
    return lambda lat: (torch.cat([(torch.as_tensor(lat).float().reshape(-1, mu.numel()) - mu) / sd, torch.ones(torch.as_tensor(lat).reshape(-1, mu.numel()).shape[0], 1)], 1) @ Wm).numpy().astype(np.float64)


def cell_path(c0, cg):
    """BFS over open maze cells; returns the list of cells from c0 to cg."""
    prev = {c0: None}; dq = deque([c0])
    while dq:
        c = dq.popleft()
        if c == cg: break
        for d in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            n = (c[0] + d[0], c[1] + d[1])
            if 0 <= n[0] < MM.shape[0] and 0 <= n[1] < MM.shape[1] and MM[n] == 0 and n not in prev: prev[n] = c; dq.append(n)
    if cg not in prev: return [c0]
    p = [cg]
    while prev[p[-1]] is not None: p.append(prev[p[-1]])
    return p[::-1]


def turn_ahead(c0, cg):
    p = cell_path(c0, cg)
    if len(p) < 2: return None
    dirs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(p[:-1], p[1:])]
    return len(dirs) >= 2 and dirs[1] != dirs[0]


def n_turns(c0, cg):
    p = cell_path(c0, cg); dirs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(p[:-1], p[1:])]
    return sum(a != b for a, b in zip(dirs[:-1], dirs[1:]))


def task(d, xy):
    sl = f"{d}/steplog.pt"; wls = sorted(glob.glob(f"{d}/wplog/*.pt")); cj = sorted(glob.glob(f"{d}/chunks/*.json"))
    if not (os.path.exists(sl) and wls and cj): return None
    S = torch.load(sl, weights_only=False); wl = torch.load(wls[-1], weights_only=False)
    succ = bool(json.load(open(cj[-1]))["episode_successes"][0])
    goal = np.asarray(S[0]["goal_xy"], dtype=np.float64).reshape(-1)[:2]; D = field(goal)
    X = np.array([np.asarray(s["qpos"], dtype=np.float64).reshape(-1)[:2] for s in S])
    end = next((i + 1 for i, s in enumerate(S) if s.get("terminated", 0) > 0), len(S)); X = X[:end]
    g = np.array([geo(D, x) for x in X]); L = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())
    cells = [cell(*x) for x in X]; seen, rev, cur = set(), 0, None
    for c in cells:
        if c != cur:
            if c in seen: rev_run = True
            else: rev_run = False
            seen.add(c); cur = c
        rev += rev_run
    W10 = X[::10]; mv = np.diff(W10, axis=0); nm = np.linalg.norm(mv, axis=1); ok = nm > 0.05
    cos = [(mv[i] @ mv[i + 1]) / (nm[i] * nm[i + 1]) for i in range(len(mv) - 1) if ok[i] and ok[i + 1]]
    reversals = sum(c < -0.5 for c in cos)
    cg = cell(*goal); st, tu = [], []
    for t in range(0, len(X) - 10, 5):
        ta = turn_ahead(cells[t], cg)
        if ta is None: continue
        (tu if ta else st).append((g[t] - g[t + 10]) / 10)
    # plans
    pl = []
    for r in wl:
        if "wall" not in r: continue
        P = xy(r["wall"]); t0 = int(r["steps_taken"]); here = X[max(min(t0, len(X)) - 1, 0)]
        gg = [geo(D, p) for p in P]; lost = max(gg[k] - min(gg[:k]) for k in range(1, len(gg)))
        depth = max(move_depth(P[k], P[k + 1]) for k in range(len(P) - 1))
        pl.append(dict(t=t0, here=here, o=xy(r["o"])[0], w1=P[1] if len(P) > 1 else P[0], lost=lost, depth=depth))
    pl = [p for p in pl if p["t"] <= end]
    track, cosp = [], []
    for a, b in zip(pl[:-1], pl[1:]):
        rm = b["here"] - a["here"]; n2 = float(rm @ rm)
        if n2 > 0.25 ** 2: track.append(float((b["w1"] - a["w1"]) @ rm / n2))
        ma, mb = a["w1"] - a["o"], b["w1"] - b["o"]
        if np.linalg.norm(ma) > 1e-3 and np.linalg.norm(mb) > 1e-3: cosp.append(float(ma @ mb / np.linalg.norm(ma) / np.linalg.norm(mb)))
    return dict(succ=succ, steps=end, eff=(g[0] - g[-1]) / max(L, 1e-6), revisit=rev / len(cells), rev100=100 * reversals / max(len(X), 1), prog_step=(g[0] - g[-1]) / end,
                start_geo=float(g[0]), turns=n_turns(cells[0], cg), st=st, tu=tu, track=track, cosp=cosp,
                E=float(np.mean([p["lost"] >= 2.0 for p in pl])) if pl else np.nan, W=float(np.mean([p["depth"] >= 0.5 for p in pl])) if pl else np.nan)


res, rows = {}, {}
for name, (root, arm) in SRC.items():
    xy = probe(arm); T = {}
    for d in sorted(glob.glob(f"{root}/t*")):
        try: r = task(d, xy)
        except Exception as e: print("skip", d, repr(e)); continue
        if r: T[int(d[-2:])] = r
    rows[name] = T
    for gname, sel in (("failed", [r for r in T.values() if not r["succ"]]), ("solved", [r for r in T.values() if r["succ"]]), ("all", list(T.values()))):
        if not sel: continue
        cat = lambda k: np.concatenate([np.asarray(r[k], dtype=float) for r in sel]) if sel else np.array([])
        st, tu, tr, cp = cat("st"), cat("tu"), cat("track"), cat("cosp")
        res.setdefault(name, {})[gname] = dict(n_tasks=len(sel), success_rate=float(np.mean([r["succ"] for r in sel])),
            path_efficiency=float(np.mean([r["eff"] for r in sel])), revisit_share=float(np.mean([r["revisit"] for r in sel])),
            reversals_per_100=float(np.mean([r["rev100"] for r in sel])), progress_per_step_m=float(np.mean([r["prog_step"] for r in sel])),
            prog_step_straight=float(st.mean()) if len(st) else np.nan, prog_step_turn=float(tu.mean()) if len(tu) else np.nan, n_straight=len(st), n_turn=len(tu),
            track_ratio_median=float(np.median(tr)) if len(tr) else np.nan, track_ratio_mean_clip=float(np.clip(tr, -3, 3).mean()) if len(tr) else np.nan,
            consec_first_move_cos_median=float(np.median(cp)) if len(cp) else np.nan, share_consec_cos_neg=float((cp < 0).mean()) if len(cp) else np.nan,
            E=float(np.nanmean([r["E"] for r in sel])), W=float(np.nanmean([r["W"] for r in sel])), start_geo=float(np.mean([r["start_geo"] for r in sel])))
    # success by number of turns on the start's shortest path
    bt = {}
    for r in T.values(): bt.setdefault(min(r["turns"], 4), []).append(r["succ"])
    res[name]["success_by_turns"] = {f"{k}{'+' if k == 4 else ''}": [float(np.mean(v)), len(v)] for k, v in sorted(bt.items())}
    print(name, json.dumps(res[name], indent=1), flush=True)
json.dump(dict(summary=res, per_task={n: {t: {**{k: v for k, v in r.items() if k not in ("st", "tu", "track", "cosp")}, "track_med": float(np.median(r["track"])) if r["track"] else float("nan"), "flip": float(np.mean(np.array(r["cosp"]) < 0)) if r["cosp"] else float("nan")} for t, r in T.items()} for n, T in rows.items()}), open(f"{OUT}/forget_summary{TAG}.json", "w"), indent=1, default=float)
ks = [("path_efficiency", "path eff.", "{:.2f}"), ("revisit_share", "revisit share", "{:.0%}"), ("reversals_per_100", "reversals/100 steps", "{:.1f}"), ("progress_per_step_m", "progress/step (m)", "{:.3f}"),
      ("prog_step_straight", "prog/step straight", "{:.3f}"), ("prog_step_turn", "prog/step turn", "{:.3f}"), ("track_ratio_median", "plan-tracks-reality", "{:.2f}"),
      ("consec_first_move_cos_median", "consec. first-move cos", "{:.2f}"), ("share_consec_cos_neg", "share cos<0", "{:.0%}"), ("E", "within-plan backtrack E", "{:.3f}"), ("W", "wall W", "{:.3f}")]
L = ["| source | outcome | tasks | " + " | ".join(k[1] for k in ks) + " |", "|" + "---|" * (3 + len(ks))]
for name in res:
    for gname in ("failed", "solved", "all"):
        s = res[name].get(gname)
        if s: L.append(f"| {name} | {gname} | {s['n_tasks']} | " + " | ".join(f.format(s[k]) if np.isfinite(s[k]) else "-" for k, _, f in ks) + " |")
L.append(""); L += [f"success by turns on the start's shortest path ({n}): " + ", ".join(f"{k} turns {v[0]:.0%} of {v[1]}" for k, v in res[n]["success_by_turns"].items()) for n in res]
open(f"{OUT}/forget_table{TAG}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OR, BL, INK, MUT, BG, GRID = "#C96A12", "#2E6BD9", "#14213D", "#5B6573", "#FAFAF7", "#E3E6EA"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 26, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
def bars(cats, getv, ylabel, fname, fmt, ref=None, ref_label=None):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150); fig.patch.set_facecolor(BG); ax.set_facecolor(BG); x = np.arange(len(cats)); w = 0.36
    vals = []
    for j, (name, col, lab) in enumerate((("plain", OR, "Plain"), ("residual", BL, "Residual"))):
        v = [getv(name, c) for c in cats]; vals += v
        ax.bar(x + (j - 0.5) * (w + 0.02), v, w, color=col, label=lab, zorder=3)
    top = max(np.nanmax(vals), ref or 0); ax.set_ylim(0, top * 1.2)
    for j, name in enumerate(("plain", "residual")):
        for xi, c in zip(x + (j - 0.5) * (w + 0.02), cats):
            vi = getv(name, c)
            if np.isfinite(vi): ax.text(xi, vi + 0.015 * top, fmt.format(vi), ha="center", va="bottom", fontsize=26, color=INK)
    if ref is not None: ax.axhline(ref, color=MUT, lw=2, ls="--", zorder=2); ax.text(x[-1] + 0.6, ref, ref_label, ha="right", va="bottom", fontsize=22, color=MUT)
    ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cats], fontsize=26); ax.set_ylabel(ylabel, fontsize=26)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(MUT)
    ax.yaxis.grid(True, color=GRID, lw=1.5, zorder=0); ax.legend(frameon=False, fontsize=26, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}{TAG}.png", facecolor=BG); fig.savefig(f"{OUT}/{fname}{TAG}.pdf", facecolor=BG); plt.close(fig)
g = lambda k: (lambda name, c: res.get(name, {}).get(c[0], {}).get(k, np.nan))
bars([("failed", "Failed tasks"), ("solved", "Solved tasks")], g("path_efficiency"), "Path efficiency\n(goal progress / path length)", "forget1_path_efficiency", "{:.2f}")
bars([("st", "Straight ahead"), ("tu", "Turn ahead")], lambda name, c: res.get(name, {}).get("all", {}).get("prog_step_straight" if c[0] == "st" else "prog_step_turn", np.nan) * 100,
     "Progress to goal (cm per step)", "forget2_straight_vs_turn", "{:.1f}")
bars([("failed", "Failed tasks"), ("solved", "Solved tasks")], g("track_ratio_median"), "Plan moves with the agent\n(waypoint shift / real move)", "forget3_plan_tracking", "{:.2f}", 1.0, "tracks reality")
print("charts ->", OUT)
