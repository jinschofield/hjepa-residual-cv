"""Dec 3: Reacher data preparation. (1) action statistics (random or trained policy?), (2) split the LeWM file into train (first 9,800 episodes)
and val (last 200), as split_cube.py does, (3) check the ported environment: set a recorded state, render, compare with the recorded frame,
and step recorded actions to compare qpos."""
import os, sys, numpy as np, h5py, hdf5plugin
from pathlib import Path
HOME = Path(os.environ["HJEPA_HOME"]); SRC = HOME / "reacher_raw" / "reacher.h5"
with h5py.File(SRC, "r") as src:
    a = src["action"][:402000]; L = src["ep_len"][:]; off = src["ep_offset"][:]
    print("ACTION mean", np.nanmean(a, 0), "std", np.nanstd(a, 0), "min", np.nanmin(a, 0), "max", np.nanmax(a, 0), "nan rows", int(np.isnan(a).any(1).sum()))
    d = a[1:201] - a[0:200]; print("ACTION lag-1 autocorrelation, episode 0:", [float(np.corrcoef(a[0:199, j], a[1:200, j])[0, 1]) for j in range(2)])
    print("EP_LEN unique", np.unique(L)[:5], "reward mean", float(np.nanmean(src["reward"][:402000])), "success max", float(np.nanmax(src["success"][:402000])))
    q = src["qpos"][:2010]; print("QPOS change over 25 steps, mean abs per joint:", np.abs(q[25:201] - q[0:176]).mean(0))
    SPLITS = {"reacher_train": (0, 9800), "reacher_val": (9800, 10000)}; STEP = 3000
    for name, (e0, e1) in SPLITS.items():
        out_p = HOME / f"{name}.h5"
        if out_p.exists(): print("have", name); continue
        r0, r1 = int(off[e0]), int(off[e1 - 1] + L[e1 - 1]); tmp = HOME / f"{name}.h5.part"
        if tmp.exists(): tmp.unlink()
        with h5py.File(tmp, "w") as dst:
            dst["ep_len"] = L[e0:e1]; dst["ep_offset"] = off[e0:e1] - r0
            for k, dd in src.items():
                if k in ("ep_len", "ep_offset"): continue
                kw = {"compression": hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE)} if dd.ndim == 4 else {}
                o = dst.create_dataset(k, shape=(r1 - r0, *dd.shape[1:]), dtype=dd.dtype, chunks=dd.chunks, **kw)
                for i in range(r0, r1, STEP):
                    b = dd[i:min(i + STEP, r1)]
                    if k == "ep_idx": b = b - e0
                    elif k == "id": b = b - r0
                    o[i - r0:i - r0 + len(b)] = b
        tmp.rename(out_p); print(f"wrote {name}.h5: {e1 - e0} episodes, {r1 - r0} steps", flush=True)
if "--env" in sys.argv:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    with h5py.File(HOME / "reacher_val.h5", "r") as f:
        px = f["pixels"][:60]; qp = f["qpos"][:60]; qv = f["qvel"][:60]; ac = f["action"][:60]
    env = ReacherDMControlWrapper(task="qpos_match", seed=0); env.reset(seed=0)
    env.set_state(qp[10], qv[10]); img = env.render(224, 224)
    print("RENDER shape", img.shape, "mean abs difference to the recorded frame (0-255):", float(np.abs(img.astype(int) - px[10].astype(int)).mean()),
          "| difference between recorded frames 10 and 35:", float(np.abs(px[35].astype(int) - px[10].astype(int)).mean()))
    for conv in ("a[t] moves t->t+1", "a[t+1] moves t->t+1"):
        env.set_state(qp[10], qv[10]); err = []
        for t in range(10, 35):
            act = ac[t] if conv.startswith("a[t]") else ac[t + 1]
            env.step(np.asarray(act)); err.append(np.abs(env.info["qpos"] - qp[t + 1]).max())
        print(f"REPLAY ({conv}): max qpos error after 1 step {err[0]:.4f}, after 25 steps {err[-1]:.4f}")
    env.set_target_qpos(qp[35]); env.set_state(qp[35], qv[35]); o, r, term, tr, info = env.step(np.zeros(2)); print("TERMINATES at the target:", term)
    env.set_state(qp[10], qv[10]); o, r, term, tr, info = env.step(np.zeros(2)); print("TERMINATES away from the target:", term)
