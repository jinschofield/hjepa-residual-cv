"""Cache the frozen DROID level 1 over WHOLE episodes (one camera view, 5 fps) in the l3_cache.py level-1 format, so that
train_l3.py --level 2 can train segmented level-2 arms on DROID without decoding video every step (Oct 27, priority 4).

    python droid_cache.py --split train --n 12000 --shard 0 --nshards 6 --pretrained $HJEPA_HOME/ckpts/droid/droid_hjepa_l2/seed1/droid_hjepa_l2_object.ckpt
    python droid_cache.py --merge $HJEPA_HOME/l3cache/droid_l1_train_s*.pt --out $HJEPA_HOME/l3cache/droid_l1_train.pt

Episodes are a seed-0 permutation of the CSV (train: droid_paths_minus16_256p.csv; val: droid_val_indist_256p.csv), the first
--n of it, split round-robin over shards; episode ids are positions in that permutation.  The left view is used.  Actions are
the 5-fps pose deltas of droid_data.poses_to_diffs (zero last row), normalised with norm_stats full_fps5 like the training
loader; pixels are the 256p frames normalised on device like main_hjepa."""
import argparse, glob, os, sys, time
from math import ceil
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decord
from droid_data import _read_metadata, load_droid_norm_stats, poses_to_diffs
import main_hjepa as M
from stable_worldmodel.data.utils import get_cache_dir


class EpisodeReader(torch.utils.data.Dataset):
    def __init__(self, paths, fps=5, max_steps=600, view="left_mp4_path"):
        self.paths, self.fps, self.max_steps, self.view = paths, fps, max_steps, view
        self.root = get_cache_dir() / "droid"

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        path = str(self.root / self.paths[i])
        try:
            meta = _read_metadata(path); mp4 = meta[self.view].split("recordings/MP4/")[-1]; cam = mp4.split(".")[0]
            npz = os.path.join(path, "trajectory.npz")
            if os.path.exists(npz):
                with np.load(npz) as tr: cart, grip = tr["cartesian_position"], tr["gripper_position"]
            else:
                import h5py
                with h5py.File(os.path.join(path, "trajectory.h5"), "r") as tr:
                    cart = np.asarray(tr["observation"]["robot_state"]["cartesian_position"]); grip = np.asarray(tr["observation"]["robot_state"]["gripper_position"])
            states = np.concatenate([cart, grip[:, None]], 1)
            vr = decord.VideoReader(os.path.join(path, "recordings/MP4", mp4), ctx=decord.cpu(0), num_threads=1)
            fstp = ceil(vr.get_avg_fps() / (4 * self.fps)); n = min(len(vr), len(states))
            idx = np.arange(0, n, fstp)[: self.max_steps]
            if len(idx) < 8: return None
            frames = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).contiguous()          # (T, 3, H, W) uint8
            st = states[idx]; act = np.concatenate([poses_to_diffs(st), np.zeros((1, 7))], 0).astype(np.float32)
            return i, frames, torch.from_numpy(act)
        except Exception as e:                                                                               # unreadable episode: skipped (the authors' loader resamples)
            print(f"skip {self.paths[i]}: {type(e).__name__}: {str(e)[:80]}", flush=True); return None


def episode_list(split, n, offset=0):
    root = get_cache_dir() / "droid"; csv = "droid_paths_minus16_256p.csv" if split == "train" else "droid_val_indist_256p.csv"
    with open(root / csv) as f: paths = [l.split()[0] for l in f if l.strip()]
    perm = np.random.default_rng(0).permutation(len(paths)); keep = perm[offset : offset + n] if n else perm[offset:]
    return [paths[k] for k in keep]


@torch.no_grad()
def encode(jepa1, frames, act, dev, a_mean, a_std, bs=192):
    embs, acts = [], []
    for s in range(0, frames.shape[0], bs):
        batch = {"pixels": frames[s : s + bs][None].to(dev), "action": ((act[s : s + bs] - a_mean) / a_std)[None].to(dev)}
        M._normalize_uint8_images_on_device(batch); info = jepa1.encode(batch)
        embs.append(info["embed_0"][0].half().cpu()); acts.append(info["action_0"][0].half().cpu())
    return torch.cat(embs), torch.cat(acts)


def pack(per_ep):
    eps = sorted(per_ep); T2 = np.array([per_ep[e][0].shape[0] for e in eps]); off = np.concatenate([[0], np.cumsum(T2)])
    return {"eps": np.array(eps), "T2": T2, "offsets": off, "emb": torch.cat([per_ep[e][0] for e in eps]), "act": torch.cat([per_ep[e][1] for e in eps])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], default="train"); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--pretrained", default=None); ap.add_argument("--out", default=None); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max_steps", type=int, default=600); ap.add_argument("--offset", type=int, default=0, help="skip the first OFFSET episodes of the permutation (episode ids keep their permutation position)"); ap.add_argument("--merge", nargs="*", default=None)
    a = ap.parse_args(); home = os.environ["HJEPA_HOME"]
    if a.merge is not None:                                                                                  # concatenate shard files into one cache
        per = {}
        for f in sorted(sum([glob.glob(g) for g in a.merge], [])):
            d = torch.load(f, map_location="cpu", weights_only=False)
            for e, t, o in zip(d["eps"], d["T2"], d["offsets"][:-1]): per[int(e)] = (d["emb"][o : o + t], d["act"][o : o + t])
            print(f"{f}: {len(d['eps'])} episodes", flush=True)
        packed = pack(per); torch.save(packed, a.out); print(f"saved {a.out}: {len(packed['eps'])} episodes, {packed['emb'].shape} states, T mean {packed['T2'].mean():.1f}", flush=True); sys.exit(0)
    ck = a.pretrained or f"{home}/ckpts/droid/droid_hjepa_l2/seed1/droid_hjepa_l2_object.ckpt"
    paths = episode_list(a.split, a.n, a.offset); mine = list(range(a.shard, len(paths), a.nshards))
    stats = load_droid_norm_stats("full_fps5"); a_mean, a_std = stats["action_mean"], stats["action_std"]
    model = torch.load(ck, map_location="cpu", weights_only=False).cuda().eval(); jepa1 = model.get_level(1)
    ds = EpisodeReader([paths[i] for i in mine], max_steps=a.max_steps)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=2 if a.workers else None)
    print(f"{a.split}: {len(paths)} episodes total, shard {a.shard}/{a.nshards} = {len(mine)}; view left; max_steps {a.max_steps}", flush=True)
    per = {}; t0 = time.time()
    for k, item in enumerate(dl):
        if item is None: continue
        j, frames, act = item; per[a.offset + mine[int(j)]] = encode(jepa1, frames, act, "cuda", a_mean, a_std)
        if (k + 1) % 100 == 0: print(f"  {k + 1}/{len(mine)} episodes  {time.time() - t0:.0f}s", flush=True)
    out = a.out or os.path.join(home, "l3cache", f"droid_l1_{a.split}_s{a.shard}.pt"); os.makedirs(os.path.dirname(out), exist_ok=True)
    packed = pack(per); torch.save(packed, out)
    print(f"saved {out}: {len(packed['eps'])} episodes, {packed['emb'].shape} states, {packed['act'].shape} actions, T mean {packed['T2'].mean():.1f}, {time.time() - t0:.0f}s", flush=True)
