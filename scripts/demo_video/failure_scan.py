"""Dec 9: per-task failure measures of the plain top level in AntMaze, from the recorded plans of the sweep (RULE_failure_task.md).
Usage: failure_scan.py <sweep_dir> <probe.pt> <resid_metrics.yaml> <out_dir>   or   failure_scan.py --single <run_dir> <probe.pt> <task>
For every plan: read out the 10 imagined level-2 states as positions, test each imagined move against the maze walls, and test
whether the plan loses imagined progress toward the goal. Writes per_task.csv, choice.json (task and moments) and the chosen
task's plain steplog and waypoint log in their own run folder for the render."""
import os, sys, glob, json, heapq, numpy as np, torch, yaml

SINGLE = sys.argv[1] == "--single"   # --single <run_dir> <probe.pt> <task>: measures of one run (e.g. the residual on the chosen task)
if SINGLE: run1, probe_p, task1 = sys.argv[2], sys.argv[3], int(sys.argv[4])
else: sweep, probe_p, resid_yaml, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
MM = np.array([[1, 1, 1, 1, 1, 1, 1, 1], [1, 0, 0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 0, 0, 0, 1], [1, 1, 0, 0, 0, 1, 1, 1],
               [1, 0, 0, 1, 0, 0, 0, 1], [1, 0, 1, 0, 0, 1, 0, 1], [1, 0, 0, 0, 1, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1]])  # OGBench 'medium'
U, OFF = 4.0, 4.0
DEPTH, LOST, NPT, RES = 0.5, 2.0, 41, 0.25

def cell(x, y): return int(np.floor((y + OFF + 0.5 * U) / U)), int(np.floor((x + OFF + 0.5 * U) / U))
def wall_depth(x, y):
    """How far (m) the point is inside a wall cell (0 if in an open cell); outside the map counts as wall."""
    i, j = cell(x, y)
    if not (0 <= i < MM.shape[0] and 0 <= j < MM.shape[1]): return U
    if MM[i, j] == 0: return 0.0
    cx, cy = j * U - OFF, i * U - OFF
    return float(min(0.5 * U - abs(x - cx), 0.5 * U - abs(y - cy)))
def move_depth(a, b): return max(wall_depth(*(a + (b - a) * s)) for s in np.linspace(0, 1, NPT))

# shortest-path distance field on a fine grid of open space (8-neighbour Dijkstra)
x_lo, y_lo = -OFF - 0.5 * U, -OFF - 0.5 * U; nx, ny = int(MM.shape[1] * U / RES), int(MM.shape[0] * U / RES)
gx = x_lo + (np.arange(nx) + 0.5) * RES; gy = y_lo + (np.arange(ny) + 0.5) * RES
FREE = np.array([[wall_depth(x, y) == 0.0 for x in gx] for y in gy])
FREE_IDX = np.argwhere(FREE)
def to_free(x, y):
    r, c = int((y - y_lo) / RES), int((x - x_lo) / RES)
    if 0 <= r < ny and 0 <= c < nx and FREE[r, c]: return r, c
    k = np.argmin((FREE_IDX[:, 0] * RES + y_lo - y) ** 2 + (FREE_IDX[:, 1] * RES + x_lo - x) ** 2); return tuple(FREE_IDX[k])
def field(goal):
    D = np.full((ny, nx), np.inf); s = to_free(*goal); D[s] = 0.0; h = [(0.0, s)]
    while h:
        d, (r, c) = heapq.heappop(h)
        if d > D[r, c]: continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr or dc) and 0 <= rr < ny and 0 <= cc < nx and FREE[rr, cc]:
                    nd = d + RES * (1.4142 if dr and dc else 1.0)
                    if nd < D[rr, cc]: D[rr, cc] = nd; heapq.heappush(h, (nd, (rr, cc)))
    return D
def geo(D, p): return float(D[to_free(*p)])

pr = torch.load(probe_p, weights_only=False); Wm, mu, sd = [torch.as_tensor(pr[k]).float() for k in ("W", "mu", "sd")]
def xy(lat):
    z = (torch.as_tensor(lat).float().reshape(-1, mu.numel()) - mu) / sd
    return (torch.cat([z, torch.ones(len(z), 1)], 1) @ Wm).numpy()
pay = torch.load("/scratch/js16012/H-JEPA_official/h_jepa/assets/eval_trajs/ant/expert_grid_d3_n50.pt", map_location="cpu", weights_only=False)

def info_xy(info, *names):
    for n in names:
        if n in info:
            v = np.asarray(torch.as_tensor(info[n]).float().numpy(), dtype=np.float64).reshape(-1)
            if v.size >= 2: return v[:2]
    return None

def scan(recs, task, steps=None):
    """Measures for one task's plans. steps: this task's step log (true positions); the info dict in the waypoint log is not used (not reliable)."""
    goal = np.asarray(steps[0]["goal_xy"], dtype=np.float64).reshape(-1)[:2] if steps else None
    if goal is None: ep = pay["data"][task]; k = [k for k in ep if "goal" in k and "xy" in k][0]; goal = np.asarray(ep[k]).reshape(-1)[:2]
    D = field(goal); plans = []
    for r in recs:
        if "wall" not in r: continue
        P = xy(r["wall"]).astype(np.float64); t0 = int(r["steps_taken"]); here = np.asarray(steps[max(min(t0, len(steps)) - 1, 0)]["qpos"], dtype=np.float64).reshape(-1)[:2] if steps else None
        depths = [move_depth(P[k], P[k + 1]) for k in range(len(P) - 1)]
        g = [geo(D, p) for p in P]; lost = [g[k] - min(g[:k]) for k in range(1, len(g))]
        kl = int(np.argmax(lost)) + 1; kw = int(np.argmax(depths))
        plans.append(dict(t=int(r["steps_taken"]), depth=max(depths), k_wall=kw, lost=max(lost), k_lost=kl,
                          k_best=int(np.argmin(g[:kl])), end_geo=g[-1], here=None if here is None else here.tolist(),
                          probe_err=None if here is None else float(np.linalg.norm(P[0] - here)), here_geo=None if here is None else geo(D, here)))
    n = len(plans); W = sum(p["depth"] >= DEPTH for p in plans) / max(n, 1); E = sum(p["lost"] >= LOST for p in plans) / max(n, 1)
    E2 = sum(b["end_geo"] - a["end_geo"] >= LOST for a, b in zip(plans[:-1], plans[1:])) / max(n - 1, 1)
    hg = [p["here_geo"] for p in plans if p["here_geo"] is not None]
    return dict(task=task, n_plans=n, W=W, E=E, E2=E2, max_depth=max((p["depth"] for p in plans), default=0), max_lost=max((p["lost"] for p in plans), default=0),
                real_progress=(hg[0] - hg[-1]) if hg else None, start_geo=hg[0] if hg else None,
                probe_err_median=float(np.median([p["probe_err"] for p in plans if p["probe_err"] is not None])) if plans else None), plans, goal

cols = ["task", "plain_success", "resid_success", "n_plans", "W", "E", "E2", "max_depth", "max_lost", "real_progress", "start_geo", "probe_err_median"]
fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
if SINGLE:
    st1 = [s for s in torch.load(f"{run1}/steplog.pt", weights_only=False) if int(s.get("chunk_start", task1)) == task1]
    m, plans, _ = scan(torch.load(sorted(glob.glob(f"{run1}/wplog/*.pt"))[-1], weights_only=False), task1, st1)
    print(f"SINGLE {run1} task {task1}: " + " ".join(f"{c} {fmt(m[c])}" for c in cols if c in m)); sys.exit(0)
resid = [bool(x) for x in yaml.safe_load(open(resid_yaml))["episode_successes"]]
rows, allplans = [], {}
for shard in sorted(glob.glob(f"{sweep}/t*")):   # one folder per task, each from a process whose first (and only valid) chunk is that task
    for wf in sorted(glob.glob(f"{shard}/wplog/tasks_*.pt")):
        task = int(os.path.basename(wf)[6:9]); recs = torch.load(wf, weights_only=False)
        cj = f"{shard}/chunks/{os.path.basename(wf)[:-3]}.json"
        succ = bool(json.load(open(cj))["episode_successes"][0]) if os.path.exists(cj) else None
        steps = [s for s in torch.load(f"{shard}/steplog.pt", weights_only=False) if int(s.get("chunk_start", -1)) == task] if os.path.exists(f"{shard}/steplog.pt") else None
        m, plans, goal = scan(recs, task, steps or None); m.update(plain_success=succ, resid_success=resid[task], shard=shard); rows.append(m); allplans[task] = (plans, goal)
rows.sort(key=lambda m: m["task"])
with open(f"{out}/per_task.csv", "w") as f:
    f.write(",".join(cols) + "\n")
    for m in rows: f.write(",".join("" if m[c] is None else (f"{m[c]:.3f}" if isinstance(m[c], float) else str(m[c])) for c in cols) + "\n")
print("task plain resid plans W E E2 maxdepth maxlost realprog probe_err")
for m in rows: print(" ".join(fmt(m[c]) for c in cols))
allp = [p for t in allplans for p in allplans[t][0]]
print(f"ALL plain plans: {len(allp)}; through a wall {np.mean([p['depth'] >= DEPTH for p in allp]):.3f}; progress lost {np.mean([p['lost'] >= LOST for p in allp]):.3f}; "
      f"median read-out error on the real state {np.median([p['probe_err'] for p in allp if p['probe_err'] is not None]):.2f} m")
for lab, sel in (("plain fails", [m for m in rows if m["plain_success"] is False]), ("plain succeeds", [m for m in rows if m["plain_success"]])):
    if sel: print(f"{lab}: {len(sel)} tasks, mean W {np.mean([m['W'] for m in sel]):.3f}, mean E {np.mean([m['E'] for m in sel]):.3f}")
cand = [m for m in rows if m["plain_success"] is False and m["resid_success"]]
if os.environ.get("RULE_V2"):   # rule v2 (RULE_failure_task.md): rule v1 leaves no task with any imagined move through a wall; drop the residual-success filter
    cand = [m for m in rows if m["plain_success"] is False]
cand.sort(key=lambda m: (-min(m["W"], m["E"]), -(m["W"] + m["E"]), m["task"]))
print("CANDIDATES (plain fails, residual succeeds):", [(m["task"], round(min(m["W"], m["E"]), 3), round(m["W"] + m["E"], 3)) for m in cand])
best = cand[0]; T = best["task"]; plans, goal = allplans[T]
pw = max(plans, key=lambda p: p["depth"]); others = [p for p in plans if p is not pw and p["lost"] >= LOST]
pl = max(others or plans, key=lambda p: p["lost"])
choice = dict(task=T, metrics={k: best[k] for k in cols}, goal=goal.tolist(),
              wall=dict(t=pw["t"], k=pw["k_wall"], depth=pw["depth"]), lost=dict(t=pl["t"], k=pl["k_lost"], k_best=pl["k_best"], lost=pl["lost"]))
json.dump(choice, open(f"{out}/choice.json", "w"), indent=1); print("CHOICE", json.dumps(choice))
# the chosen task's plain run, in its own folder for the render
dst = f"{out}/task{T}_plain"; os.makedirs(f"{dst}/wplog", exist_ok=True)
sh = best["shard"]
if not os.path.exists(f"{sh}/steplog.pt"): print(f"task {T}: no step log; re-run it alone for the render"); sys.exit(0)
steps = [s for s in torch.load(f"{sh}/steplog.pt", weights_only=False) if int(s.get("chunk_start", -1)) == T]
torch.save(steps, f"{dst}/steplog.pt"); torch.save(torch.load(f"{sh}/wplog/tasks_{T:03d}-{T + 1:03d}.pt", weights_only=False), f"{dst}/wplog/tasks_{T:03d}-{T + 1:03d}.pt")
print(f"plain run of task {T}: {len(steps)} steps -> {dst}")
