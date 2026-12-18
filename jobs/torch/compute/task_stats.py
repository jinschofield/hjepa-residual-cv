import torch, numpy as np, json
d = torch.load("/scratch/js16012/H-JEPA_official/h_jepa/assets/eval_trajs/pusht/goal_offset_75_val.pt", map_location="cpu", weights_only=False)
def show(x, p="", depth=0):
    if isinstance(x, dict):
        for k, v in x.items(): show(v, f"{p}.{k}", depth + 1)
    elif isinstance(x, (list, tuple)): print(p, type(x).__name__, len(x)); [show(v, f"{p}[{i}]", depth + 1) for i, v in enumerate(x[:2])]
    elif hasattr(x, "shape"): print(p, tuple(x.shape), getattr(x, "dtype", None))
    else: print(p, repr(x)[:120])
def find(x, key):
    if isinstance(x, dict):
        if key in x: return x[key]
        for v in x.values():
            r = find(v, key)
            if r is not None: return r
st = np.stack([x["state"][0].numpy() for x in d["data"]]); gs = np.stack([x["state"][-1].numpy() for x in d["data"]]); print("episodes", len(set(d["episodes_idx"])), "steps", d["start_steps"][:10], "stepidx", d["data"][0]["step_idx"][[0,-1]].tolist())
if st is not None and gs is not None:
    ag = np.linalg.norm(gs[:, :2] - st[:, :2], axis=1); bl = np.linalg.norm(gs[:, 2:4] - st[:, 2:4], axis=1)
    an = np.abs(gs[:, 4] - st[:, 4]); an = np.degrees(np.minimum(an, 2 * np.pi - an)); comb = np.linalg.norm(gs[:, :4] - st[:, :4], axis=1)
    ok0 = (comb < 20) & (an < 20)
    q = lambda a: dict(median=float(np.median(a)), mean=float(a.mean()), p25=float(np.percentile(a, 25)), p75=float(np.percentile(a, 75)))
    r = dict(n=len(st), agent_disp_px=q(ag), block_disp_px=q(bl), block_rot_deg=q(an), combined_pos_diff=q(comb), zero_action_already_success=int(ok0.sum()),
             block_moves_lt20px_and_lt20deg=int(((bl < 20) & (an < 20)).sum()))
    print(json.dumps(r, indent=1)); json.dump(r, open("/scratch/js16012/hjepa_talks/cv_thu/compute/pusht75_task_stats.json", "w"), indent=1)
