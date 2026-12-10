"""Dec 9 (v3): short side-by-side clip of one AntMaze task, plain and residual, same start and goal.
Replays the logged true states (qpos, qvel) in MuJoCo; top-down camera that follows each ant, then zooms out to the whole maze.
Draws each model's real path as a growing trail (plain orange, residual blue), the goal disc, and plain's current imagined
waypoints faintly (ridge read-out of the level-2 states, fitted on training episodes only). Optional 1 s label at one moment.
Usage: render_v3.py <task> <out_dir> <run_plain> <probe_plain> <run_resid> <probe_resid>
Env: V3_SECONDS (motion part, default 10), V3_FPS (25), V3_ZOOMOUT (1.0 s), V3_HOLD (1.5 s), V3_VIEW (view width as a share of the maze, 0.42),
     V3_MOMENT ("lost:<t>:<k>:<k_best>" or empty)."""
import os, sys, glob, subprocess, numpy as np, torch, mujoco, gymnasium as gym
sys.path.insert(0, "/scratch/js16012/H-JEPA_official"); import stable_worldmodel  # noqa: F401 (registers swm/ envs)
from PIL import Image, ImageDraw, ImageFont

task, out = int(sys.argv[1]), sys.argv[2]
SEC, FPS = float(os.environ.get("V3_SECONDS", 10)), int(os.environ.get("V3_FPS", 25))
ZOOM_S, HOLD_S, VIEW = float(os.environ.get("V3_ZOOMOUT", 1.0)), float(os.environ.get("V3_HOLD", 1.5)), float(os.environ.get("V3_VIEW", 0.42))
SIZE, CW, CH = 920, 1920, 1080
ORANGE, BLUE, NAVY = (0.79, 0.42, 0.07, 1.0), (0.18, 0.42, 0.85, 1.0), (0.08, 0.13, 0.24, 1.0)
os.makedirs(out, exist_ok=True)

def load(run, probe):
    S = [{k: np.asarray(v).reshape(-1) for k, v in st.items()} for st in torch.load(f"{run}/steplog.pt", weights_only=False)]
    S = [s for s in S if int(s.get("chunk_start", [task])[0]) == task] or S
    end = len(S)
    for i, s in enumerate(S):
        if float(np.max(s.get("terminated", [0]))) > 0 or float(np.max(s.get("truncated", [0]))) > 0: end = i + 1; break
    S = S[:end]
    w = sorted(glob.glob(f"{run}/wplog/tasks_{task:03d}-*.pt")); recs = torch.load(w[-1], weights_only=False)
    pr = torch.load(probe, weights_only=False); Wm, mu, sd = [torch.as_tensor(pr[k]).float() for k in ("W", "mu", "sd")]
    def xy(lat):
        z = (torch.as_tensor(lat).float().reshape(-1, mu.numel()) - mu) / sd
        return (torch.cat([z, torch.ones(len(z), 1)], 1) @ Wm).numpy()
    plans = [(int(r["steps_taken"]), xy(r["wall"])) for r in recs if "wall" in r]
    reached = bool(float(np.max(S[-1].get("success", [0]))) > 0 or float(np.max(S[-1].get("terminated", [0]))) > 0)
    return dict(steps=S, plans=plans, reached=reached)

P = [load(sys.argv[3], sys.argv[4]), load(sys.argv[5], sys.argv[6])]
P[0].update(col=ORANGE, label="plain", rgb=(201, 106, 18), wp=True); P[1].update(col=BLUE, label="residual", rgb=(46, 107, 217), wp=False)
goal = P[0]["steps"][0]["goal_xy"][:2].astype(np.float64)
print("goal", goal, "| steps", [len(p["steps"]) for p in P], "| reached", [p["reached"] for p in P], flush=True)

env = gym.make("swm/OGBAntMaze-v0", width=64, height=64, camera_name="back", maze_type="medium", dataset_type="stitch", ob_type="pixels")
env.reset(seed=0); inner = env.unwrapped if not hasattr(env.unwrapped, "env") else env.unwrapped.env; model, data = inner.model, inner.data
mm = np.asarray(inner.maze_map); u = inner._maze_unit
xs = [j * u - inner._offset_x for j in range(mm.shape[1])]; ys = [i * u - inner._offset_y for i in range(mm.shape[0])]
CX, CY = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2; SPAN = max(max(xs) - min(xs), max(ys) - min(ys)) + u
model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), SIZE); model.vis.global_.offheight = max(int(model.vis.global_.offheight), SIZE)
ren = mujoco.Renderer(model, height=SIZE, width=SIZE)
TANF = np.tan(np.deg2rad(model.vis.global_.fovy / 2))
def cam_for(cx, cy, width):
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.lookat[:] = [cx, cy, 0.0]
    c.elevation, c.azimuth = -90.0, 90.0; c.distance = 0.5 * width / TANF * 1.02; return c

def add(scene, gtype, size, pos, rgba, p0=None, p1=None, width=0.0):
    if scene.ngeom >= scene.maxgeom: return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.array(size, dtype=np.float64), np.array(pos, dtype=np.float64), np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    if p0 is not None: mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64))
    scene.ngeom += 1

def render(p, t, cam, hl=None):
    S = p["steps"]; tt = min(t, len(S) - 1); s = S[tt]
    inner.set_state(s["qpos"].astype(np.float64), s["qvel"].astype(np.float64)); mujoco.mj_forward(model, data)
    ren.update_scene(data, camera=cam); sc = ren.scene
    D = cam.distance; lx, ly = cam.lookat[0], cam.lookat[1]
    L = lambda x, y, z: [lx + (x - lx) * (D - z) / D, ly + (y - ly) * (D - z) / D, z]   # drawn at height z over floor point (x, y)
    add(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [1.0, 0, 0.05], [goal[0], goal[1], 0.06], NAVY)
    tw = 0.10 + 0.08 * (D / (0.5 * SPAN / TANF))           # trail a little thicker when zoomed out
    tr = [S[i]["qpos"][:2] for i in range(0, tt + 1, 2)] + [s["qpos"][:2]]
    for a, b in zip(tr[:-1], tr[1:]): add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], p["col"], L(a[0], a[1], 2.3), L(b[0], b[1], 2.3), tw)
    if p["wp"]:
        cur = [pl for pl in p["plans"] if pl[0] <= tt]
        if cur:
            wps = cur[-1][1]; faint = p["col"][:3] + (0.35,); prev = s["qpos"][:2]
            for w in wps:
                add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], faint, L(prev[0], prev[1], 2.5), L(w[0], w[1], 2.5), 0.05)
                add(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.25, 0, 0], L(w[0], w[1], 2.5), faint); prev = w
            if hl is not None:
                for kk in hl:
                    w = wps[kk]
                    for ang in np.linspace(0, 2 * np.pi, 20, endpoint=False):
                        a = w + 0.7 * np.array([np.cos(ang), np.sin(ang)]); b = w + 0.7 * np.array([np.cos(ang + np.pi / 10), np.sin(ang + np.pi / 10)])
                        add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], NAVY, L(a[0], a[1], 2.6), L(b[0], b[1], 2.6), 0.07)
    return ren.render()

import matplotlib.font_manager as fm
FONT = ImageFont.truetype(fm.findfont("DejaVu Sans:bold"), 44); LFONT = ImageFont.truetype(fm.findfont("DejaVu Sans:bold"), 36)
top = (CH - SIZE) // 2 + 30; X = [20, CW - 20 - SIZE]
def canvas(imgs, label=None):
    img = Image.new("RGB", (CW, CH), (250, 250, 247)); d = ImageDraw.Draw(img)
    for x, a, p in zip(X, imgs, P):
        img.paste(Image.fromarray(a), (x, top)); w = d.textlength(p["label"], font=FONT); d.text((x + (SIZE - w) / 2, top - 70), p["label"], font=FONT, fill=p["rgb"])
    if label:
        w = d.textlength(label, font=LFONT); bx = X[0] + (SIZE - w) / 2
        d.rounded_rectangle([bx - 20, top + 20, bx + w + 20, top + 78], radius=12, fill=(255, 255, 255), outline=(20, 33, 61), width=4)
        d.text((bx, top + 28), label, font=LFONT, fill=(20, 33, 61))
    return img

T = max(len(p["steps"]) for p in P); nmov = int(round(SEC * FPS)); nz = int(round(ZOOM_S * FPS)); nh = int(round(HOLD_S * FPS))
mom = os.environ.get("V3_MOMENT", ""); mt = None
if mom:
    _, a, b, c = mom.split(":"); mt, mk = int(a), (int(c), int(b))
ff = "/scratch/js16012/envs/ts/bin/ffmpeg"; mp4 = f"{out}/demo_task{task}_v3.mp4"
proc = subprocess.Popen([ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CW}x{CH}", "-r", str(FPS), "-i", "-",
                         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow", "-movflags", "+faststart", mp4],
                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
vw = VIEW * SPAN; ema = [p["steps"][0]["qpos"][:2].astype(np.float64).copy() for p in P]; nfr = 0; still = None; lab_until = -1
for f in range(nmov + nz + nh):
    t = min(int(round(f * (T - 1) / max(nmov - 1, 1))), T - 1)
    if f < nmov:
        cams = []
        for i, p in enumerate(P):
            a = p["steps"][min(t, len(p["steps"]) - 1)]["qpos"][:2]; ema[i] = 0.85 * ema[i] + 0.15 * a
            cx = np.clip(ema[i][0], CX - (SPAN - vw) / 2, CX + (SPAN - vw) / 2); cy = np.clip(ema[i][1], CY - (SPAN - vw) / 2, CY + (SPAN - vw) / 2)
            cams.append(cam_for(cx, cy, vw))
    else:
        g = min((f - nmov + 1) / max(nz, 1), 1.0); g = g * g * (3 - 2 * g); cams = []
        for i in range(2):
            cx = np.clip(ema[i][0], CX - (SPAN - vw) / 2, CX + (SPAN - vw) / 2); cy = np.clip(ema[i][1], CY - (SPAN - vw) / 2, CY + (SPAN - vw) / 2)
            cams.append(cam_for(cx + (CX - cx) * g, cy + (CY - cy) * g, vw + (SPAN - vw) * g))
    hl = None; label = None
    if mt is not None and f < nmov and t >= mt and lab_until < 0: lab_until = f + FPS   # label for 1 s, motion continues
    if 0 <= f < lab_until: hl, label = mk, "progress lost"
    img = canvas([render(P[0], t, cams[0], hl), render(P[1], t, cams[1])], label)
    proc.stdin.write(np.asarray(img).tobytes()); nfr += 1
    if f == nmov // 3: still = img
    if f % 50 == 0: print(f"frame {f}/{nmov + nz + nh} step {t}", flush=True)
proc.stdin.close(); err = proc.stderr.read().decode()[-400:]; rc = proc.wait(); print("ffmpeg rc", rc, err if rc else "", flush=True)
img.save(f"{out}/demo_task{task}_v3_last.png"); img.save(f"{out}/demo_task{task}_v3_still.png"); still.save(f"{out}/demo_task{task}_v3_early.png")
for p in P: print(f"RESULT {p['label']}: steps {len(p['steps'])}, reached goal {p['reached']}", flush=True)
print(f"wrote {mp4} {os.path.getsize(mp4)} bytes, {nfr} frames at {FPS} fps = {nfr / FPS:.1f} s", flush=True)
