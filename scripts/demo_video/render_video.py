"""Dec 9: side-by-side demo video of one AntMaze task, plain top level against the residual one.
Each panel replays the logged true states (qpos, qvel per step) in MuJoCo and renders a top-down view of the whole maze
at high resolution; this render is separate from the 64 px 'back' camera the model sees, which is not changed.
On top of the maze it draws, in 3-D: the real path so far (dark), the goal (the maze's own target marker, moved to the goal),
and the top level's current imagined waypoints (orange for plain, blue for the residual), read out as positions with a
ridge read-out fitted on training episodes only (fit_posprobe.py). Waypoints are the plan made at the latest planning call.
Usage: render_video.py <task> <out_dir> <arm_plain> <run_plain> <probe_plain> <arm_resid> <run_resid> <probe_resid>"""
import os, sys, glob, subprocess, numpy as np, torch, mujoco, gymnasium as gym
sys.path.insert(0, "/scratch/js16012/H-JEPA_official"); import stable_worldmodel  # noqa: F401 (registers swm/ envs)
from PIL import Image

task, out = int(sys.argv[1]), sys.argv[2]
panels = [dict(arm=sys.argv[3], run=sys.argv[4], probe=sys.argv[5], rgba=(0.79, 0.42, 0.07, 1.0)),
          dict(arm=sys.argv[6], run=sys.argv[7], probe=sys.argv[8], rgba=(0.18, 0.42, 0.85, 1.0))]
SIZE, FPS, HOLD = int(os.environ.get("DEMO_SIZE", 920)), int(os.environ.get("DEMO_FPS", 15)), int(os.environ.get("DEMO_HOLD", 30))
FREEZE = int(os.environ.get("DEMO_FREEZE", 36))   # frames held at each failure moment
import json
MOM = json.load(open(os.environ["DEMO_MOMENTS"])) if os.environ.get("DEMO_MOMENTS") else None   # failure_scan.py choice.json
CW, CH = 1920, 1080  # full-HD canvas: two square panels side by side, labels above them
os.makedirs(out, exist_ok=True)

def load_panel(p):
    steps = [{k: np.asarray(v).reshape(-1) for k, v in st.items()} for st in torch.load(f"{p['run']}/steplog.pt", weights_only=False)]
    w = sorted(glob.glob(f"{p['run']}/wplog/*.pt")); recs = torch.load(w[-1], weights_only=False) if w else []
    pr = torch.load(p["probe"], weights_only=False)
    Wm, mu, sd = [torch.as_tensor(pr[k]).float() for k in ("W", "mu", "sd")]
    def xy(lat):
        z = (torch.as_tensor(lat).float().reshape(-1, mu.numel()) - mu) / sd
        return (torch.cat([z, torch.ones(len(z), 1)], 1) @ Wm).numpy()
    plans = [(int(r["steps_taken"]), xy(r["wall"]) if "wall" in r else None, xy(r["o"])[0]) for r in recs]
    lr = [r for r in recs if all(k in r for k in ("wend", "g", "o"))]
    if lr:
        recs_all, recs = recs, lr
        d = lambda a, b: float((torch.as_tensor(a).float().reshape(-1) - torch.as_tensor(b).float().reshape(-1)).norm())
        claim = [d(r["wend"], r["g"]) / max(d(r["o"], r["g"]), 1e-9) for r in recs]
        real = d(recs[-1]["o"], recs[-1]["g"]) / max(d(recs[0]["o"], recs[0]["g"]), 1e-9)
        p["latent"] = (float(np.median(claim)), real)
        print(f"LATENT {p['arm']}: {len(lr)}/{len(recs_all)} plans; median planned end distance / current distance {np.median(claim):.2f} (min {min(claim):.2f}, max {max(claim):.2f}); real latent distance at the last plan / at the first plan {real:.2f}", flush=True)
        recs = recs_all
    # cut at the first terminated or truncated step (no frames from an auto-reset)
    end = len(steps)
    for i, s in enumerate(steps):
        if float(np.max(s.get("terminated", [0]))) > 0 or float(np.max(s.get("truncated", [0]))) > 0: end = i + 1; break
    p.update(steps=steps[:end], plans=plans, reached=bool(float(np.max(steps[end - 1].get("terminated", [0]))) > 0 or float(np.max(steps[end - 1].get("success", [0]))) > 0) if end else False)
    return p

for p in panels: load_panel(p)
keys = list(panels[0]["steps"][0].keys()); print("step keys", keys, flush=True)
qk = "qpos" if "qpos" in keys else [k for k in keys if "qpos" in k][0]
vk = "qvel" if "qvel" in keys else ([k for k in keys if "qvel" in k] or [None])[0]

env = gym.make("swm/OGBAntMaze-v0", width=64, height=64, camera_name="back", maze_type="medium", dataset_type="stitch", ob_type="pixels")
env.reset(seed=0); inner = env.unwrapped if not hasattr(env.unwrapped, "env") else env.unwrapped.env; model, data = inner.model, inner.data
goal_xy = None
for p in panels:
    for k in ("goal_xy", "goal_pos", "target_xy"):
        if k in p["steps"][0] and np.size(p["steps"][0][k]) >= 2: goal_xy = np.asarray(p["steps"][0][k])[:2]
if goal_xy is None:
    pay = torch.load("/scratch/js16012/H-JEPA_official/h_jepa/assets/eval_trajs/ant/expert_grid_d3_n50.pt", map_location="cpu", weights_only=False)
    ep = pay["data"][task]; cand = [k for k in ep if "goal" in k and ("xy" in k or "qpos" in k or "pos" in k)]
    print("payload goal keys", cand, flush=True); goal_xy = np.asarray(ep[cand[0]]).reshape(-1)[:2]
print("goal xy", goal_xy, flush=True)

mm = np.asarray(inner.maze_map); u = inner._maze_unit
xs = [j * u - inner._offset_x for j in range(mm.shape[1])]; ys = [i * u - inner._offset_y for i in range(mm.shape[0])]
cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2; span = max(max(xs) - min(xs), max(ys) - min(ys)) + u
model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), SIZE); model.vis.global_.offheight = max(int(model.vis.global_.offheight), SIZE)
ren = mujoco.Renderer(model, height=SIZE, width=SIZE)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.lookat[:] = [cx, cy, 0.0]
cam.elevation, cam.azimuth = -90.0, 90.0
cam.distance = 0.5 * span / np.tan(np.deg2rad(model.vis.global_.fovy / 2)) * 1.02

def L(x, y, zz):
    """Overlay point at height zz drawn over floor point (x, y): the top-down camera's perspective would shift it outward, so move it in."""
    s = (cam.distance - zz) / cam.distance; return [cx + (x - cx) * s, cy + (y - cy) * s, zz]

def add(scene, gtype, size, pos, rgba, p0=None, p1=None, width=0.0):
    if scene.ngeom >= scene.maxgeom: return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.array(size, dtype=np.float64), np.array(pos, dtype=np.float64), np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    if p0 is not None: mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64))
    scene.ngeom += 1

def frame(p, t, hl=None):
    s = p["steps"][min(t, len(p["steps"]) - 1)]
    qv = s[vk] if vk else np.zeros(model.nv)
    inner.set_state(np.asarray(s[qk], dtype=np.float64), np.asarray(qv, dtype=np.float64)); mujoco.mj_forward(model, data)
    ren.update_scene(data, camera=cam); sc = ren.scene; z = float(os.environ.get('DEMO_Z', 1.2))
    add(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [1.0, 0, 0.05], [goal_xy[0], goal_xy[1], 0.06], (0.08, 0.13, 0.24, 1.0))
    tt = min(t, len(p["steps"]) - 1)
    trail = [np.asarray(p["steps"][i][qk][:2]) for i in range(0, tt + 1, 3)]
    for a, b in zip(trail[:-1], trail[1:]): add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], (0.42, 0.45, 0.50, 0.95), L(a[0], a[1], z), L(b[0], b[1], z), 0.12)
    cur = [pl for pl in p["plans"] if pl[0] <= tt and pl[1] is not None]
    if cur:
        _, wps, _ = cur[-1]; here = np.asarray(p["steps"][tt][qk][:2]); prev = here
        for w in wps:
            add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], p["rgba"], L(prev[0], prev[1], z + 0.2), L(w[0], w[1], z + 0.2), 0.10)
            add(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.45, 0, 0], L(w[0], w[1], z + 0.2), p["rgba"]); prev = w
        NAVY = (0.08, 0.13, 0.24, 1.0)
        if hl and hl[0] == "wall":     # the imagined move that goes into the wall, drawn thick in navy
            k = hl[1]; a, b = wps[k], wps[k + 1]
            add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], NAVY, L(a[0], a[1], z + 0.5), L(b[0], b[1], z + 0.5), 0.22)
            add(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.6, 0, 0], L(b[0], b[1], z + 0.5), NAVY)
        if hl and hl[0] == "lost":     # the closest imagined state and the later one that falls back, ringed in navy
            for kk in (hl[2], hl[1]):
                w = wps[kk]
                for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                    a = w + 0.9 * np.array([np.cos(ang), np.sin(ang)]); b = w + 0.9 * np.array([np.cos(ang + 2 * np.pi / 24), np.sin(ang + 2 * np.pi / 24)])
                    add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], NAVY, L(a[0], a[1], z + 0.5), L(b[0], b[1], z + 0.5), 0.09)
            a, b = wps[hl[2]], wps[hl[1]]
            add(sc, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], NAVY, L(a[0], a[1], z + 0.5), L(b[0], b[1], z + 0.5), 0.14)
    return ren.render()

n = max(len(p["steps"]) for p in panels) + HOLD; gap = CW - 2 * SIZE - 2 * 20
from PIL import ImageDraw, ImageFont
try:
    import matplotlib.font_manager as fm; FONT = ImageFont.truetype(fm.findfont("DejaVu Sans:bold"), 44)
except Exception:
    FONT = ImageFont.load_default()
top = (CH - SIZE) // 2 + 30; x0 = 20; x1 = 20 + SIZE + gap
try: LFONT = ImageFont.truetype(fm.findfont("DejaVu Sans:bold"), 40)
except Exception: LFONT = FONT
def canvas(a, b, label=None):
    img = Image.new("RGB", (CW, CH), (250, 250, 247)); img.paste(Image.fromarray(a), (x0, top)); img.paste(Image.fromarray(b), (x1, top))
    d = ImageDraw.Draw(img)
    if label:   # short label on the plain panel at a failure moment
        w = d.textlength(label, font=LFONT); bx = x0 + (SIZE - w) / 2
        d.rounded_rectangle([bx - 24, top + 24, bx + w + 24, top + 24 + 64], radius=14, fill=(255, 255, 255), outline=(20, 33, 61), width=4)
        d.text((bx, top + 33), label, font=LFONT, fill=(20, 33, 61))
    for x, lab, col in ((x0, "plain", (201, 106, 18)), (x1, "residual", (46, 107, 217))):
        w = d.textlength(lab, font=FONT); d.text((x + (SIZE - w) / 2, top - 70), lab, font=FONT, fill=col)
    return np.asarray(img)
ff = "/scratch/js16012/envs/ts/bin/ffmpeg"; mp4 = f"{out}/demo_task{task}.mp4"
proc = subprocess.Popen([ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CW}x{CH}", "-r", str(FPS), "-i", "-",
                         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow", "-movflags", "+faststart", mp4],
                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
still = None; stops = {}
if MOM:   # freeze at the step where the failure plan becomes the current plan
    stops[int(MOM["wall"]["t"])] = ("wall", int(MOM["wall"]["k"]), None, "imagined move through the wall")
    stops.setdefault(int(MOM["lost"]["t"]), ("lost", int(MOM["lost"]["k"]), int(MOM["lost"]["k_best"]), "progress lost"))
    print("freeze at", stops, flush=True)
nfr = 0
for t in range(n):
    img = canvas(frame(panels[0], t), frame(panels[1], t))
    proc.stdin.write(img.astype(np.uint8).tobytes()); nfr += 1
    if t in stops:
        kind, k, kb, lab = stops[t]
        img = canvas(frame(panels[0], t, (kind, k, kb)), frame(panels[1], t), lab)
        for _ in range(FREEZE): proc.stdin.write(img.astype(np.uint8).tobytes()); nfr += 1
        Image.fromarray(img).save(f"{out}/demo_task{task}_{kind}.png")
        if still is None or kind == "wall": still = img
    if still is None and t == min(int(os.environ.get("DEMO_STILL", 45)), n - 1): still = img
    if t % 50 == 0: print(f"frame {t}/{n}", flush=True)
proc.stdin.close(); err = proc.stderr.read().decode()[-400:]; rc = proc.wait(); print("ffmpeg rc", rc, err if rc else "", flush=True)
Image.fromarray(img).save(f"{out}/demo_task{task}_last.png"); Image.fromarray(still).save(f"{out}/demo_task{task}_still.png")
for p in panels:
    print(f"RESULT {p['arm']}: steps {len(p['steps'])}, reached goal {p['reached']}, planning calls {len(p['plans'])}", flush=True)
print(f"wrote {mp4} {os.path.getsize(mp4)} bytes, {nfr} frames at {FPS} fps = {nfr / FPS:.1f} s", flush=True)
