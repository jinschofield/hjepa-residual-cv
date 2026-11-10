"""UG-STR milestone 1 analysis: realised outcome G_d of held durations d in {1,2,3} from identical training snapshots.
Reads results/ugstr/<env>/<arm>/<setting>/fd<d>/p<seed>/chunks/*.json written with HJEPA_TRACE_STATE=1.
G_d = goal progress over the budget: AntMaze = reduction of the maze geodesic distance to goal_xy (grid BFS on the medium
maze, unit 4); Push-T = reduction of the env's success distance (agent+block position norm, px) and of the block angle gap.
Reports per setting: mean G_d, success within budget, hindsight best-d histogram, headroom = mean_t max_d G - max_d mean_t G,
regret of each fixed d, and a headroom figure."""
import argparse, glob, json, os, collections, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M = np.array([[1,1,1,1,1,1,1,1],[1,0,0,1,1,0,0,1],[1,0,0,1,0,0,0,1],[1,1,0,0,0,1,1,1],[1,0,0,1,0,0,0,1],[1,0,1,0,0,1,0,1],[1,0,0,0,1,0,0,1],[1,1,1,1,1,1,1,1]])
UNIT, OFF, RES = 4.0, 4.0, 0.5
def _free(x, y):
    i = int((y + OFF + 0.5 * UNIT) / UNIT); j = int((x + OFF + 0.5 * UNIT) / UNIT)
    return 0 <= i < 8 and 0 <= j < 8 and M[i, j] == 0
_geo_cache = {}
def geodesic_field(goal):
    """BFS distance (in maze units) from every free fine-grid node to the goal; cached per goal cell."""
    key = (round(float(goal[0]), 1), round(float(goal[1]), 1))
    if key in _geo_cache: return _geo_cache[key]
    xs = np.arange(-OFF - 0.5 * UNIT, 8 * UNIT - OFF - 0.5 * UNIT + 1e-6, RES); n = len(xs)
    free = np.array([[_free(x, y) for x in xs] for y in xs]); D = np.full((n, n), np.inf)
    gi = int(np.argmin(np.abs(xs - goal[1]))); gj = int(np.argmin(np.abs(xs - goal[0])))
    if not free[gi, gj]:
        ii, jj = np.where(free); k = np.argmin((ii - gi) ** 2 + (jj - gj) ** 2); gi, gj = ii[k], jj[k]
    D[gi, gj] = 0; q = collections.deque([(gi, gj)])
    while q:
        i, j = q.popleft()
        for di, dj, c in ((1,0,1),(-1,0,1),(0,1,1),(0,-1,1),(1,1,2**.5),(1,-1,2**.5),(-1,1,2**.5),(-1,-1,2**.5)):
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < n and free[a, b] and D[a, b] > D[i, j] + c * RES: D[a, b] = D[i, j] + c * RES; q.append((a, b))
    _geo_cache[key] = (xs, D); return xs, D
def geo_dist(xy, goal):
    xs, D = geodesic_field(goal); i = int(np.argmin(np.abs(xs - xy[1]))); j = int(np.argmin(np.abs(xs - xy[0]))); v = D[i, j]
    if not np.isfinite(v):                                                     # inside a wall after rounding: nearest free node
        ii, jj = np.where(np.isfinite(D)); k = np.argmin((ii - i) ** 2 + (jj - j) ** 2); v = D[ii[k], jj[k]]
    return float(v)
def load_setting(root, env):
    """-> dict task_index -> {d: {seed: {progress, final_dist, start_dist, success, ...}}} (one entry per planner seed)"""
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    for d in (1, 2, 3):
        for f in sorted(glob.glob(f"{root}/fd{d}/p*/chunks/tasks_*.json")):
            seed = int(f.split("/p")[-1].split("/")[0]); out_d = lambda t: out[t][d].setdefault(seed, {})
            c = json.load(open(f)); t0 = int(os.path.basename(f).split("_")[1].split("-")[0])
            succ = c["episode_successes"]
            if env == "ant":
                tr = np.asarray(c["trace_xy"]); goals = np.asarray(c["goal_xy"])
                for k in range(tr.shape[0]):
                    g = goals[k].reshape(-1)[:2]; s0 = geo_dist(tr[k, 0, :2], g); s1 = geo_dist(tr[k, -1, :2], g)
                    out[t0 + k][d][seed] = dict(progress=s0 - s1, start_dist=s0, final_dist=s1, success=bool(succ[k]), eucl0=float(np.linalg.norm(tr[k, 0, :2] - g)), eucl1=float(np.linalg.norm(tr[k, -1, :2] - g)))
            else:
                bp = np.asarray(c["trace_block_pose"]); ag = np.asarray(c["trace_pos_agent"]); gs = np.asarray(c["goal_state"])
                for k in range(bp.shape[0]):
                    g = gs[k].reshape(-1); gpos = np.concatenate([g[:2], g[2:4]]); gang = g[4]
                    def sd(t):
                        cur = np.concatenate([ag[k, t, :2], bp[k, t, :2]]); a = abs((bp[k, t, 2] % (2*np.pi)) - (gang % (2*np.pi))); a = min(a, 2*np.pi - a)
                        return float(np.linalg.norm(cur - gpos)), float(a)
                    p0, a0 = sd(0); p1, a1 = sd(-1)
                    out[t0 + k][d][seed] = dict(progress=p0 - p1, start_dist=p0, final_dist=p1, success=bool(succ[k]), angle_gain=a0 - a1, start_angle=a0, final_angle=a1)
    return out
def summarise(tasks, label, thr):
    """Seed-averaged outcome per task and duration; the noise floor is the seed-to-seed spread of the same (task, d) when >= 2 seeds exist."""
    T = sorted(t for t, v in tasks.items() if all(d in v and len(v[d]) for d in (1, 2, 3)))
    if not T: return None
    seeds = sorted(set(sd for t in T for d in (1, 2, 3) for sd in tasks[t][d]))
    def gm(t, d): return float(np.mean([r["progress"] for r in tasks[t][d].values()]))
    G = np.array([[gm(t, d) for d in (1, 2, 3)] for t in T]); S = np.array([[np.mean([r["success"] for r in tasks[t][d].values()]) for d in (1, 2, 3)] for t in T])
    # noise floor and seed agreement, on tasks with both of the first two seeds for every d
    noise = None; agree = None; agree_dec = None; n_pair = 0
    if len(seeds) >= 2:
        s1, s2 = seeds[:2]; P = [t for t in T if all(s1 in tasks[t][d] and s2 in tasks[t][d] for d in (1, 2, 3))]; n_pair = len(P)
        if P:
            G1 = np.array([[tasks[t][d][s1]["progress"] for d in (1, 2, 3)] for t in P]); G2 = np.array([[tasks[t][d][s2]["progress"] for d in (1, 2, 3)] for t in P])
            diff = np.abs(G1 - G2); noise = float(np.median(diff)); agree = float((G1.argmax(1) == G2.argmax(1)).mean())
            sp = np.sort(G1, 1); dec = (sp[:, -1] - sp[:, -2]) > 2 * noise                     # decisive under seed 1 by a margin of 2 noise floors
            agree_dec = float((G1[dec].argmax(1) == G2[dec].argmax(1)).mean()) if dec.any() else None
            thr = max(thr, 2 * noise)
    # leave-one-seed-out cross-validated oracle: choose d per task from the other seeds, score it on the held-out seed,
    # against the best fixed d chosen on the other seeds and scored on the same held-out seed
    cv = None
    if len(seeds) >= 2:
        gains, agree_lo, n_cv = [], [], 0
        common = [sd for sd in seeds if sum(all(sd in tasks[t][d] for d in (1, 2, 3)) for t in T) >= 0.5 * len(T)]   # seeds run for every d
        full = [t for t in T if all(set(common) <= set(tasks[t][d]) for d in (1, 2, 3))]
        if len(full) >= 10 and len(common) >= 2:
            Gs = np.array([[[tasks[t][d][sd]["progress"] for d in (1, 2, 3)] for sd in common] for t in full])   # (task, seed, d)
            for k, sd in enumerate(common):
                others = [i for i in range(len(common)) if i != k]
                sel = Gs[:, others, :].mean(1).argmax(1)                                   # per-task choice from the other seeds
                fixed = int(Gs[:, others, :].mean((0, 1)).argmax())                       # best fixed d on the other seeds
                held = Gs[:, k, :]; gains.append(float((held[np.arange(len(full)), sel] - held[:, fixed]).mean()))
                agree_lo.append(float((sel == held.argmax(1)).mean()))
            cv = dict(n=len(full), seeds=common, gain_cv_oracle_minus_best_fixed=float(np.mean(gains)), gain_per_heldout_seed=[round(g, 2) for g in gains],
                      heldout_agreement_with_selection=float(np.mean(agree_lo)))
    mean_d = G.mean(0); best_fixed = int(np.argmax(mean_d)); per_task_best = G.max(1); headroom = per_task_best.mean() - mean_d.max()
    sp = np.sort(G, 1); margin = sp[:, -1] - sp[:, -2]; decisive = margin > thr; bestd = np.bincount(G.argmax(1), minlength=3)
    bestd_dec = np.bincount(G[decisive].argmax(1), minlength=3) if decisive.any() else np.zeros(3, int)
    regret = per_task_best[:, None] - G
    r = dict(label=label, n=len(T), seeds=seeds, mean_G=mean_d.round(3).tolist(), success=S.mean(0).round(3).tolist(), best_fixed_d=best_fixed + 1,
             headroom=float(headroom), headroom_rel=float(headroom / max(abs(mean_d.max()), 1e-6)), mean_regret_of_fixed=regret.mean(0).round(3).tolist(),
             best_d_counts=bestd.tolist(), decisive_threshold=float(thr), decisive_share=float(decisive.mean()), best_d_counts_decisive=bestd_dec.tolist(),
             headroom_decisive_only=float((per_task_best - G[:, best_fixed])[decisive].mean()) if decisive.any() else 0.0,
             spread_median=float(np.median(G.max(1) - G.min(1))), seed_noise_median=noise, seed_agreement_best_d=agree, seed_agreement_decisive=agree_dec, n_seed_pairs=n_pair, cv=cv)
    return r, G
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="/scratch/js16012/hjepa_home/results/ugstr"); ap.add_argument("--out", default="/scratch/js16012/JepaMagic/results/hjepa/figures/program")
    a = ap.parse_args(); rows = []; panels = []
    for env in ("pusht", "ant"):
        thr = 10.0 if env == "pusht" else 0.5                                   # noise floor for "decisive" tasks: 10 px / 0.5 maze units
        for arm in sorted(glob.glob(f"{a.root}/{env}/*/")):
            arm_name = os.path.basename(arm.rstrip("/"))
            for S in ("A", "B", "A/b100", "B/b100"):
                if not os.path.isdir(f"{arm}{S}"): continue
                r = summarise(load_setting(f"{arm}{S}", env), f"{env} {arm_name} {S}", thr)
                if r is None: continue
                rows.append(r[0]); panels.append((r[0], r[1], env)); print(json.dumps(r[0]))
    json.dump(rows, open(f"{a.root}/oracle_summary.json", "w"), indent=1)
    noisy = [r for r in rows if r.get("seed_noise_median") is not None]
    if noisy:                                                                 # headroom against the planner-seed noise floor, per setting
        fig, ax = plt.subplots(figsize=(1.6 * len(noisy) + 2, 3.4)); x = np.arange(len(noisy)); w = 0.38
        ax.bar(x - w / 2, [r["headroom"] for r in noisy], w, color="#9467bd", label="hindsight oracle minus best fixed duration")
        ax.bar(x + w / 2, [r["seed_noise_median"] for r in noisy], w, color="#7f7f7f", label="same task, same duration, second planner seed: median |difference|")
        for k, r in enumerate(noisy): ax.text(k, max(r["headroom"], r["seed_noise_median"]) + 2, f"best-d agreement\nacross seeds {100*r['seed_agreement_best_d']:.0f}%", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([r["label"].replace("pusht_l2o_", "").replace("l2o_", "").replace("pusht ", "Push-T ").replace("ant ", "AntMaze ") for r in noisy], fontsize=7.5)
        ax.set_ylabel("goal progress over the budget (env units)"); ax.axhline(0, color="k", lw=0.6); ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.25))
        ax.set_title("Is the per-task best duration a signal or planner noise? (chance agreement = 33%)", loc="left", fontsize=9.5, fontweight="bold", pad=38)
        fig.tight_layout(); fig.savefig(f"{a.out}/ugstr_oracle_noise.png", dpi=200, bbox_inches="tight"); print("saved noise figure")
    if panels:
        fig, ax = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.2), squeeze=False); ax = ax[0]
        for k, (r, G, env) in enumerate(panels):
            adv = G.max(1) - G[:, r["best_fixed_d"] - 1]
            ax[k].hist(adv, bins=20, color="#9467bd"); ax[k].axvline(0, color="k", lw=0.8)
            ax[k].set_title(f"{r['label']}\nbest fixed d={r['best_fixed_d']}, headroom {r['headroom']:.2f}", fontsize=8.5, loc="left")
            ax[k].set_xlabel("per-task best d minus best fixed d\n(" + ("px of goal distance" if env == "pusht" else "maze units of geodesic progress") + ")", fontsize=8)
        ax[0].set_ylabel("tasks"); fig.suptitle("Oracle headroom: realised progress over 40 actions, held durations 1/2/3 from identical snapshots", fontsize=9.5, y=1.02)
        fig.tight_layout(); fig.savefig(f"{a.out}/ugstr_oracle_headroom.png", dpi=200, bbox_inches="tight"); print("saved figure")
if __name__ == "__main__": main()
