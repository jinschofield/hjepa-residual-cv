"""Dec 9 (v4, part 1): plain only, task 35, camera on the ant; at the plan where an imagined move goes deepest into a wall
(failure_scan.py choice.json, rule v2) the clip holds for FREEZE seconds with that move drawn thick and a label.
Usage: render_part1.py <run_plain> <probe_plain> <choice.json> <out.mp4>"""
import os, sys, json, glob, subprocess, numpy as np, torch, mujoco, gymnasium as gym
sys.path.insert(0, "/scratch/js16012/H-JEPA_official"); import stable_worldmodel  # noqa: F401
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm
run, probe, choice, mp4 = sys.argv[1:5]
C = json.load(open(choice)); task, tw, kw = C["task"], int(C["wall"]["t"]), int(C["wall"]["k"])
FPS, SPS, FREEZE, PAD, VIEW = 25, 15.0, 1.5, 0.6, 0.42     # steps per second of motion; seconds after the freeze
SIZE, CW, CH = 980, 1920, 1080
ORANGE, NAVY = (0.79, 0.42, 0.07, 1.0), (0.08, 0.13, 0.24, 1.0)
S = [{k: np.asarray(v).reshape(-1) for k, v in st.items()} for st in torch.load(f"{run}/steplog.pt", weights_only=False)]
S = [s for s in S if int(s.get("chunk_start", [task])[0]) == task]
recs = torch.load(sorted(glob.glob(f"{run}/wplog/tasks_{task:03d}-*.pt"))[-1], weights_only=False)
pr = torch.load(probe, weights_only=False); Wm, mu, sd = [torch.as_tensor(pr[k]).float() for k in ("W", "mu", "sd")]
xy = lambda lat: (torch.cat([(torch.as_tensor(lat).float().reshape(-1, mu.numel()) - mu) / sd, torch.ones(torch.as_tensor(lat).reshape(-1, mu.numel()).shape[0], 1)], 1) @ Wm).numpy()
plans = [(int(r["steps_taken"]), xy(r["wall"])) for r in recs if "wall" in r]
goal = S[0]["goal_xy"][:2].astype(np.float64)
env = gym.make("swm/OGBAntMaze-v0", width=64, height=64, camera_name="back", maze_type="medium", dataset_type="stitch", ob_type="pixels")
env.reset(seed=0); inner = env.unwrapped if not hasattr(env.unwrapped, "env") else env.unwrapped.env; model, data = inner.model, inner.data
mm = np.asarray(inner.maze_map); u = inner._maze_unit
xs = [j * u - inner._offset_x for j in range(mm.shape[1])]; ys = [i * u - inner._offset_y for i in range(mm.shape[0])]
CX, CY = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2; SPAN = max(max(xs) - min(xs), max(ys) - min(ys)) + u
model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), SIZE); model.vis.global_.offheight = max(int(model.vis.global_.offheight), SIZE)
ren = mujoco.Renderer(model, height=SIZE, width=SIZE); TANF = np.tan(np.deg2rad(model.vis.global_.fovy / 2))
def add(sc, gtype, size, pos, rgba, p0=None, p1=None, width=0.0):
    if sc.ngeom >= sc.maxgeom: return
    g = sc.geoms[sc.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.array(size, dtype=np.float64), np.array(pos, dtype=np.float64), np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    if p0 is not None: mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64))
    sc.ngeom += 1
def frame(t, cxy, hl):
    s = S[min(t, len(S) - 1)]
    inner.set_state(s["qpos"].astype(np.float64), s["qvel"].astype(np.float64)); mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.lookat[:] = [cxy[0], cxy[1], 0]; cam.elevation, cam.azimuth = -90.0, 90.0
    vw = VIEW * SPAN; cam.distance = 0.5 * vw / TANF * 1.02; D = cam.distance
    L = lambda x, y, z: [cxy[0] + (x - cxy[0]) * (D - z) / D, cxy[1] + (y - cxy[1]) * (D - z) / D, z]
    ren.update_scene(data, camera=cam); sc = ren.scene
    add(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [1.0, 0, 0.05], [goal[0], goal[1], 0.06], NAVY)
    tr = [S[i]["qpos"][:2] for i in range(0, t + 1, 2)] + [s["qpos"][:2]]
    for a, b in zip(tr[:-1], tr[1:]): add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], ORANGE, L(a[0], a[1], 2.3), L(b[0], b[1], 2.3), 0.10)
    cur = [pl for pl in plans if pl[0] <= t]
    if cur:
        wps = cur[-1][1]; prev = s["qpos"][:2]; col = ORANGE if hl else ORANGE[:3] + (0.55,)
        for w in wps:
            add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], col, L(prev[0], prev[1], 2.5), L(w[0], w[1], 2.5), 0.07)
            add(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.32, 0, 0], L(w[0], w[1], 2.5), col); prev = w
        if hl:
            a, b = wps[kw], wps[kw + 1]
            add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], NAVY, L(a[0], a[1], 2.7), L(b[0], b[1], 2.7), 0.22)
            add(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.5, 0, 0], L(b[0], b[1], 2.7), NAVY)
    return ren.render()
F44 = ImageFont.truetype(fm.findfont("DejaVu Sans:bold"), 44); F36 = ImageFont.truetype(fm.findfont("DejaVu Sans:bold"), 36); F30 = ImageFont.truetype(fm.findfont("DejaVu Sans"), 30)
x0, y0 = (CW - SIZE) // 2, 70
def canvas(a, label):
    img = Image.new("RGB", (CW, CH), (250, 250, 247)); img.paste(Image.fromarray(a), (x0, y0)); d = ImageDraw.Draw(img)
    w = d.textlength("plain", font=F44); d.text((x0 - w - 30, y0 + 10), "plain", font=F44, fill=(201, 106, 18))
    d.text((20, CH - 44), "Task 35: plain's plan", font=F30, fill=(20, 33, 61))
    if label:
        w = d.textlength(label, font=F36); bx = x0 + (SIZE - w) / 2
        d.rounded_rectangle([bx - 20, y0 + 20, bx + w + 20, y0 + 78], radius=12, fill=(255, 255, 255), outline=(20, 33, 61), width=4)
        d.text((bx, y0 + 28), label, font=F36, fill=(20, 33, 61))
    return img
ff = "/scratch/js16012/envs/ts/bin/ffmpeg"
proc = subprocess.Popen([ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CW}x{CH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                         "-crf", "21", "-preset", "slow", "-movflags", "+faststart", mp4], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
t_end = min(tw + int(PAD * SPS), len(S) - 1); nmov = int(round(t_end / SPS * FPS)); ema = S[0]["qpos"][:2].astype(np.float64).copy(); n = 0; froze = False
for f in range(nmov + 1):
    t = int(round(f * t_end / nmov)); ema = 0.8 * ema + 0.2 * S[t]["qpos"][:2]
    img = canvas(frame(t, ema, False), None); proc.stdin.write(np.asarray(img).tobytes()); n += 1
    if t >= tw and not froze:
        froze = True; img = canvas(frame(t, ema, True), "plain imagines a move through the wall")
        for _ in range(int(FREEZE * FPS)): proc.stdin.write(np.asarray(img).tobytes()); n += 1
        img.save(mp4.replace(".mp4", "_wall.png"))
proc.stdin.close(); rc = proc.wait(); print("ffmpeg rc", rc, "| frames", n, f"= {n / FPS:.1f} s", "| wall plan t", tw, "k", kw, flush=True)
