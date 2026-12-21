"""Dec 4: the Reacher environment check alone (render against a recorded validation frame, replay of recorded actions, termination).
Reads reacher_val.h5 only, so it works after the raw file is removed."""
import os, sys, numpy as np, h5py, hdf5plugin
from pathlib import Path
HOME = Path(os.environ["HJEPA_HOME"])
if True:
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
