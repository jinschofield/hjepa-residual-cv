"""Dec 9: does the CPU (OSMesa) render of the AntMaze 'back' camera match the recorded frames the model was trained on?
Sets recorded validation states (qpos, qvel) and compares the 64 px render with the recorded pixels (0-255 scale)."""
import os, sys, numpy as np, h5py, gymnasium as gym
sys.path.insert(0, "/scratch/js16012/H-JEPA_official"); import stable_worldmodel  # registers swm/ envs
H = os.environ["HJEPA_HOME"]; f = h5py.File(f"{H}/visual_antmaze_medium_stitch_val.h5", "r")
print("h5 keys", list(f.keys()))
env = gym.make("swm/OGBAntMaze-v0", width=64, height=64, camera_name="back", maze_type="medium", dataset_type="stitch", ob_type="pixels")
env.reset(seed=0); inner = env.unwrapped if not hasattr(env.unwrapped, "env") else env.unwrapped.env
off = f["ep_offset"][:]; maes = []
for e in (0, 7, 23):
    for t in (0, 40, 120):
        i = int(off[e] + t); qpos = f["qpos"][i]; qvel = f["qvel"][i] if "qvel" in f else np.zeros(inner.model.nv)
        inner.set_state(qpos, qvel)
        img = np.asarray(inner.render())
        rec = f["pixels"][i]
        if img.shape != rec.shape: print("shape", img.shape, rec.shape); img = img[: rec.shape[0], : rec.shape[1]]
        mae = float(np.abs(img.astype(np.float32) - rec.astype(np.float32)).mean()); maes.append(mae); print(f"ep {e} t {t}: MAE {mae:.2f}", flush=True)
        if e == 0 and t == 40:
            from PIL import Image; Image.fromarray(np.concatenate([rec, img], 1).astype(np.uint8)).resize((256, 128), Image.NEAREST).save("/scratch/js16012/hjepa_vision_demo/render_check.png")
print(f"RENDER CHECK mean MAE {np.mean(maes):.2f} max {np.max(maes):.2f} (0-255 scale)")
