"""Control: copy a segmented level-3 run and force its planner to use a fixed duration (planning-horizon effect only)."""
import os, shutil, sys, torch
src, dst, d = sys.argv[1], sys.argv[2], (sys.argv[3] if (sys.argv[3] == "random" or sys.argv[3].startswith("min")) else int(sys.argv[3])); H = os.environ["HJEPA_HOME"]
s, t = f"{H}/ckpts/ant/{src}/seed42", f"{H}/ckpts/ant/{dst}/seed42"; os.makedirs(t, exist_ok=True)
m = torch.load(f"{s}/{src}_object.ckpt", map_location="cpu", weights_only=False)
if isinstance(d, str) and d.startswith("min"): m.get_level(m.num_levels).min_dur = int(d[3:])          # e.g. min2: head-chosen durations floored at 2
else: m.get_level(m.num_levels).force_dur = d
torch.save(m, f"{t}/{dst}_object.ckpt"); shutil.copy(f"{s}/normalizer.pt", t); shutil.copy(f"{s}/config.yaml", t); open(f"{t}/DONE", "w").write(f"forced duration {d} from {src}\n")
print("saved", f"{t}/{dst}_object.ckpt")
