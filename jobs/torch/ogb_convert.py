"""Nov 30: convert official OGBench image datasets (npz) to the h5 layout the H-JEPA loader reads (pixels, action, qpos, qvel, ep_len, ep_offset, ...).
usage: ogb_convert.py <out name> <kind: maze|scene> <npz> [<npz> ...]   (several npz files are concatenated in the order given)"""
import sys, os, numpy as np, h5py
H = os.environ["HJEPA_HOME"]; out, kind, files = sys.argv[1], sys.argv[2], sys.argv[3:]
path = f"{H}/{out}.h5"; tmp = path + ".part"
with h5py.File(tmp, "w") as f:
    ds = {}; n_tot = 0; ep_len = []; src = []
    def put(key, arr):
        if key not in ds:
            ch = (100,) + arr.shape[1:] if key == "pixels" else ((1000,) + arr.shape[1:] if arr.ndim > 1 else (10000,))
            ds[key] = f.create_dataset(key, shape=(0,) + arr.shape[1:], maxshape=(None,) + arr.shape[1:], dtype=arr.dtype, chunks=ch)
        d = ds[key]; a = d.shape[0]; d.resize(a + arr.shape[0], axis=0)
        for i in range(0, arr.shape[0], 20000): d[a + i:a + i + 20000] = arr[i:i + 20000]
    for fi, fn in enumerate(files):
        z = np.load(fn); term = z["terminals"].astype(bool); n = len(term); ends = np.flatnonzero(term)
        if len(ends) == 0 or ends[-1] != n - 1: ends = np.append(ends, n - 1)
        lens = np.diff(np.concatenate([[-1], ends])).astype(np.int32); assert lens.sum() == n and (lens > 1).all(), (fn, lens.min(), lens.sum(), n)
        print(os.path.basename(fn), "transitions", n, "episodes", len(lens), "length min/median/max", int(lens.min()), int(np.median(lens)), int(lens.max()), flush=True)
        qpos = z["qpos"].astype(np.float32); qvel = z["qvel"].astype(np.float32); act = z["actions"].astype(np.float32)
        put("action", act); put("qpos", qpos); put("qvel", qvel)
        if kind == "maze": put("xy", qpos[:, :2].astype(np.float32)); put("proprio", np.concatenate([qpos[:, 2:], qvel], 1))
        else:
            bs = z["button_states"].astype(np.float32) if "button_states" in z.files else np.zeros((n, 0), np.float32)
            put("observation", np.concatenate([qpos, qvel, bs], 1)); put("button_states", bs)
        put("ep_idx", np.repeat(np.arange(len(ep_len), len(ep_len) + len(lens), dtype=np.int32), lens)); put("step_idx", np.concatenate([np.arange(l, dtype=np.int64) for l in lens]))
        put("source", np.full(n, fi, np.int8)); put("terminated", term)
        px = z["observations"]; assert px.dtype == np.uint8 and px.shape[1:] == (64, 64, 3), (px.shape, px.dtype); put("pixels", px); del px
        ep_len += lens.tolist(); n_tot += n
    ep_len = np.asarray(ep_len, np.int32); f.create_dataset("ep_len", data=ep_len); f.create_dataset("ep_offset", data=np.concatenate([[0], np.cumsum(ep_len)[:-1]]).astype(np.int64))
    f.attrs["sources"] = ",".join(os.path.basename(x) for x in files)
    print("wrote", out, {k: (v.shape, str(v.dtype)) for k, v in ds.items()}, "episodes", len(ep_len), "action abs max", float(np.abs(ds["action"][:100000]).max()), flush=True)
os.replace(tmp, path)
