"""Dec 1: is the skill prior safe for the evaluation tasks?  For each environment: encode the reference trajectories of the evaluation tasks
(the expert's own route for each task) with the frozen lower level, turn them into top-level actions, and ask how far those RIGHT actions sit
outside the prior p(action | state): z2 = mean squared deviation in units of the prior's spread; the planner is charged for z2 above the tolerance.
The same numbers for held-out training data are the reference.  CPU only.  usage: prior_fit_eval.py ENV"""
import os, sys, json, numpy as np, torch, h5py
R = "/scratch/js16012/H-JEPA_official/h_jepa"; sys.path.insert(0, R); os.chdir(R)
import l3_cache as LC, main_hjepa as M
from omegaconf import OmegaConf
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; TOL = float(os.environ.get("TOL", 3.0)); torch.manual_seed(0)
SPEC = {"ant": ("", "ant_", "ant/expert_grid_d3_n50.pt", "l1_val.pt"), "fourroom": ("fourroom_", "fourroom_", "fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt", "fourroom_l1_val.pt"),
        "pusht": ("pusht_", "pusht_", "pusht/goal_offset_75_val.pt", "pusht_l1_val.pt"), "cube": ("cube_", "cube_", "ogbench/goal_offset_20_pickup_val.pt", "cube_l1_val.pt")}
pre, cp, traj, valcache = SPEC[env]; cfg = LC.load_train_config(f"{cp}hjepa_l2_seg"); OmegaConf.set_struct(cfg, False)
# 1. the evaluation trajectories as an h5 file with the dataset's columns (Cube and Push-T tasks are windows of the validation data itself: use that cache)
SAME = env in ("pusht", "cube"); name = f"evaltraj_{env}"; path = f"{H}/{name}.h5"
if not SAME and not os.path.exists(path):
    d = torch.load(f"{R}/assets/eval_trajs/{traj}", map_location="cpu", weights_only=False)["data"]; cols = {}; lens = []
    need = [k for k in cfg.data.dataset.keys_to_load]; mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    for t in d:
        T = len(np.asarray(t["action"])); lens.append(T)
        for k in need:
            if k == "pixels":
                x = np.asarray(t["observation"]) if ("observation" in t and np.asarray(t["observation"]).ndim == 4 and np.asarray(t["observation"]).shape[-1] == 3) else np.asarray(t["pixels"])
                if x.shape[1] == 3 and x.shape[-1] != 3: x = np.transpose(x, (0, 2, 3, 1))
                if x.dtype != np.uint8:
                    x = x.astype(np.float32); x = (x * std + mean) if x.min() < -0.05 else x; x = np.clip(x * (255.0 if x.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
                v = x
            elif k in t: v = np.asarray(t[k])
            else: v = np.zeros((T, 1), np.float32)   # a bookkeeping column the model does not read
            cols.setdefault(k, []).append(v[:T])
    cols = {k: np.concatenate(v) for k, v in cols.items() if len(v) == len(d)}; missing = [k for k in need if k not in cols]
    with h5py.File(path + ".part", "w") as f:
        for k, v in cols.items(): f.create_dataset(k, data=v, chunks=((100,) + v.shape[1:]) if k == "pixels" else None)
        f.create_dataset("ep_len", data=np.asarray(lens, np.int32)); f.create_dataset("ep_offset", data=np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64))
    os.replace(path + ".part", path); print(env, "wrote", name, "episodes", len(lens), "steps", int(np.sum(lens)), "columns", {k: (v.shape, str(v.dtype)) for k, v in cols.items()}, "missing", missing, flush=True)
# 2. lower-level latents of those trajectories (the l3_cache routine, on the CPU)
out = f"{H}/l3cache/{valcache}" if SAME else f"{H}/l3cache/{name}_l1.pt"
if not os.path.exists(out):
    cfg.data.dataset.val_name = name
    if "val_total_transitions" in cfg.data.dataset: del cfg.data.dataset["val_total_transitions"]
    train, val = LC.build_datasets(cfg, H); eps = sorted({ep for ep, _ in val.clip_indices})
    model = torch.load(f"{H}/ckpts/{env}/{cp}hjepa_l2/seed42/{cp}hjepa_l2_object.ckpt", map_location="cpu", weights_only=False).eval()
    per_ep = LC.encode_level2_episodes(model, val, eps, "cpu", 4, M._normalize_uint8_images_on_device, level=1); packed = LC.pack(per_ep); torch.save(packed, out)
    print(env, "cached", len(packed["eps"]), "episodes", tuple(packed["emb"].shape), flush=True)
# 3. how far the real actions sit outside the prior
def z2_of(cache_path, arm):
    vc = Cache(cache_path, "cpu"); j = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max)
    P = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/skill_prior.pt", map_location="cpu", weights_only=False); g = torch.nn.Sequential(torch.nn.Linear(P["in"], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 2 * P["out"])); g.load_state_dict(P["g"]); g.eval()
    zs, zu = [], []
    with torch.no_grad():
        for e in vc.eps:
            T = vc.T2[e]; n = (T - 1) // 2
            if n < 1: continue
            emb, act = vc.episode(e) if hasattr(vc, "episode") else (vc.emb[vc.off[e]:vc.off[e] + T].float(), vc.act[vc.off[e]:vc.off[e] + T].float())
            h, _, lat = segment_states_and_actions(j, emb[None, : 2 * n + 1], act[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
            h0 = h[0, :n].float(); a = lat[0, :n].float(); za = (a - P["mu_a"]) / P["sd_a"]; m, ls = g((h0 - P["mu_h"]) / P["sd_h"]).chunk(2, -1)
            zs.append((((za - m) / ls.clamp(-4.0, 2.0).exp()) ** 2).mean(-1)); zu.append((za ** 2).mean(-1))
    z, u = torch.cat(zs), torch.cat(zu)
    return dict(n=int(len(z)), mean=float(z.mean()), over_tol=float((z > TOL).float().mean()), p90=float(z.quantile(0.90)), p95=float(z.quantile(0.95)), p99=float(z.quantile(0.99)), charge=float(torch.relu(z - TOL).mean()),
                uncond_mean=float(u.mean()), uncond_over_tol=float((u > TOL).float().mean()), uncond_charge=float(torch.relu(u - TOL).mean()))
res = {}
for arm in [f"{pre}l2o_fixed2", f"{pre}l2o_fixed2_ts43", f"{pre}l2o_fixed2_ts44"]:
    try:
        ev = z2_of(out, arm); va = z2_of(f"{H}/l3cache/{valcache}", arm); res[arm] = dict(eval=ev, heldout=va)
        print(f"{env} {arm} | tolerance {TOL} | RIGHT actions of the evaluation tasks: mean z2 {ev['mean']:.2f}, over tolerance {ev['over_tol']:.2f}, mean charge {ev['charge']:.2f}, percentiles 90/95/99: {ev['p90']:.1f}/{ev['p95']:.1f}/{ev['p99']:.1f} (n {ev['n']}) | held-out training data: mean {va['mean']:.2f}, over {va['over_tol']:.2f}, charge {va['charge']:.2f} | prior that ignores the state, evaluation: mean {ev['uncond_mean']:.2f}, over {ev['uncond_over_tol']:.2f}, charge {ev['uncond_charge']:.2f}; held-out: over {va['uncond_over_tol']:.2f}", flush=True)
    except Exception as ex:
        import traceback; traceback.print_exc(); print("FAIL", arm, repr(ex)[:300], flush=True)
json.dump(res, open(f"{H}/results/diag/prior_fit_eval_{env}.json", "w"), indent=1)
