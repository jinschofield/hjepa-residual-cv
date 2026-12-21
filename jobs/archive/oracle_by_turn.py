"""Dec 1: which Push-T tasks do the true waypoints rescue?  Per task: how far the block must turn and move (from the expert's route), against success with
the model's own waypoints and with the true waypoints (best model, lower-level action cost off, planner seed 42, CPU evaluation)."""
import torch, numpy as np, json, glob
from scipy.stats import spearmanr
d = torch.load("/scratch/js16012/hjepa_home/eval_trajs/pusht/goal_offset_75_val.pt", map_location="cpu", weights_only=False)["data"]; st = [np.asarray(t["state"], np.float32) for t in d]
ang = np.array([abs(((s[-1, 4] - s[0, 4] + np.pi) % (2 * np.pi)) - np.pi) for s in st]) * 180 / np.pi; blk = np.array([np.linalg.norm(s[-1, 2:4] - s[0, 2:4]) for s in st])
H = "/scratch/js16012/hjepa_home/results/"
def load(tag):
    r = np.full(len(st), np.nan)
    for f in glob.glob(H + tag + "/p42/chunks/tasks_*.json"): r[int(f.split("tasks_")[1][:3])] = float(json.load(open(f))["episode_successes"][0])
    return r
R = {"own waypoints": load("pusht_l2o_fact_uni_resid_fd2/cpu_ctl0"), "true, by time": load("pusht_l2o_fact_uni_resid_fd2/cpu_orct"), "true, by progress": load("pusht_l2o_fact_uni_resid_fd2/cpu_orcp"),
     "plain control": load("pusht_l2o_fixed2_ft_ctl_fd2/cpu"), "plain + waypoint loss": load("pusht_l2o_fixed2_ft_wp0.1_fd2/cpu")}
ok = ~np.isnan(np.stack(list(R.values()))).any(0); print("tasks finished by all five runs:", int(ok.sum()))
cuts = np.quantile(ang[ok], [0, 1 / 3, 2 / 3, 1])
for i, lab in enumerate(["small turn", "medium turn", "large turn"]):
    m = ok & (ang >= cuts[i]) & ((ang <= cuts[i + 1]) if i == 2 else (ang < cuts[i + 1]))
    print(f"{lab:12s} (n {int(m.sum()):2d}, median {np.median(ang[m]):5.0f} deg, block move {np.median(blk[m]):4.0f}): " + " | ".join(f"{k} {100 * v[m].mean():3.0f}%" for k, v in R.items()))
print("all" + " " * 34 + " | ".join(f"{k} {100 * v[ok].mean():3.0f}%" for k, v in R.items()))
a, b = R["own waypoints"], R["true, by time"]; resc = ok & (a == 0) & (b == 1); lost = ok & (a == 1) & (b == 0); both0 = ok & (a == 0) & (b == 0)
print(f"rescued by true waypoints: n {int(resc.sum())}, median turn {np.median(ang[resc]):.0f} deg | failed either way: n {int(both0.sum())}, median turn {np.median(ang[both0]):.0f} deg | lost with true waypoints: n {int(lost.sum())}")
for k, v in R.items(): rho, p = spearmanr(ang[ok], v[ok]); print(f"   success against block turn, {k:22s}: rank correlation {rho:+.2f} (p {p:.3f})")
