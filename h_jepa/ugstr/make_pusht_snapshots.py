"""UG-STR milestone 1: training-only Push-T snapshot tasks in the official eval_trajs format.
Each record is a 2-row window: row 0 = start (restored exactly via _set_state), row -1 = goal (state 75 steps later in the
same training episode, as in the official validation tasks).  Never drawn from the validation file."""
import argparse, numpy as np, torch
try:
    import hdf5plugin  # registers the compression filters the pixel datasets use
except Exception:
    pass
import h5py
ap = argparse.ArgumentParser(); ap.add_argument("--h5", default="/scratch/js16012/hjepa_home/pusht_expert_train.h5"); ap.add_argument("--n", type=int, default=240)
ap.add_argument("--offset", type=int, default=75); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", required=True)
a = ap.parse_args(); rng = np.random.default_rng(a.seed); h = h5py.File(a.h5, "r")
L = h["ep_len"][:]; O = h["ep_offset"][:]; ok = np.where(L > a.offset + 10)[0]; eps = rng.choice(ok, size=a.n, replace=False)
data, starts, ep_idx = [], [], []
for e in sorted(eps.tolist()):
    s = int(rng.integers(5, L[e] - a.offset - 1)); rows = [O[e] + s, O[e] + s + a.offset]
    rec = {"action": torch.from_numpy(np.stack([h["action"][r] for r in rows])).float(),
           "episode_idx": torch.tensor([e, e]), "pixels": torch.from_numpy(np.stack([h["pixels"][r] for r in rows])).permute(0, 3, 1, 2).contiguous(),
           "proprio": torch.from_numpy(np.stack([h["proprio"][r] for r in rows])).float(), "state": torch.from_numpy(np.stack([h["state"][r] for r in rows])).float(),
           "step_idx": torch.tensor([s, s + a.offset])}
    data.append(rec); starts.append(0); ep_idx.append(e)
payload = {"data": data, "columns": ["action", "episode_idx", "pixels", "proprio", "state", "step_idx"], "episodes_idx": ep_idx, "start_steps": starts,
           "goal_offset_steps": a.offset, "eval_budget": 50, "process": {"ugstr": "training snapshots", "h5": a.h5, "seed": a.seed, "n": a.n}}
torch.save(payload, a.out); print("saved", a.out, len(data), "tasks; pixels", tuple(data[0]["pixels"].shape), data[0]["pixels"].dtype)
