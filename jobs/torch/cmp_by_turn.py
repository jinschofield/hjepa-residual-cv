import torch, numpy as np, json, glob
d = torch.load("/scratch/js16012/hjepa_home/eval_trajs/pusht/goal_offset_75_val.pt", map_location="cpu", weights_only=False)["data"]; st = [np.asarray(t["state"], np.float32) for t in d]
ang = np.array([abs(((s[-1, 4] - s[0, 4] + np.pi) % (2 * np.pi)) - np.pi) for s in st]) * 180 / np.pi; H = "/scratch/js16012/hjepa_home/results/"
def load(tag):
    r = np.full(len(st), np.nan)
    for f in glob.glob(H + tag + "/p42/chunks/tasks_*.json"): r[int(f.split("tasks_")[1][:3])] = float(json.load(open(f))["episode_successes"][0])
    return r
R = {"best, control": load("pusht_l2o_fact_uni_resid_ft_ctl_fd2/cpu"), "best + composition": load("pusht_l2o_fact_uni_resid_ft_cmp_fd2/cpu"), "plain, control": load("pusht_l2o_fixed2_ft_ctl_fd2/cpu"), "plain, through solver": load("pusht_l2o_fixed2_ft_dm0.1_fd2/cpu")}
ok = ~np.isnan(np.stack(list(R.values()))).any(0); print("tasks finished by all:", int(ok.sum())); cuts = np.quantile(ang[ok], [0, 1 / 3, 2 / 3, 1])
for i, lab in enumerate(["small turn", "medium turn", "large turn"]):
    m = ok & (ang >= cuts[i]) & ((ang <= cuts[i + 1]) if i == 2 else (ang < cuts[i + 1])); print(f"{lab:12s} (n {int(m.sum()):2d}, median {np.median(ang[m]):4.0f} deg): " + " | ".join(f"{k} {100 * v[m].mean():3.0f}%" for k, v in R.items()))
print("all" + " " * 26 + " | ".join(f"{k} {100 * v[ok].mean():3.0f}% ({int(v[ok].sum())}/{int(ok.sum())})" for k, v in R.items()))
a, b = R["best, control"], R["best + composition"]; print(f"only control solves {int((ok & (a == 1) & (b == 0)).sum())}, only composition solves {int((ok & (a == 0) & (b == 1)).sum())}")
