"""Control: copy a segmented level-3 run and force its planner to use a fixed duration (planning-horizon effect only)."""
import os, shutil, sys, torch
src, dst, d = sys.argv[1], sys.argv[2], (sys.argv[3] if (sys.argv[3].startswith("random") or sys.argv[3].startswith("min") or sys.argv[3] in ("adapt", "adaptdown", "adaptup", "event", "free")) else int(sys.argv[3])); H = os.environ["HJEPA_HOME"]   # adapt (Nov 3): uncertainty-adaptive length at planning
E = os.environ.get("HJEPA_CKPT_ENV", "ant"); SD = os.environ.get("CKPT_SEED", "42"); s, t = f"{H}/ckpts/{E}/{src}/seed{SD}", f"{H}/ckpts/{E}/{dst}/seed{SD}"; os.makedirs(t, exist_ok=True)   # CKPT_SEED: joint runs live under seed<N>   # HJEPA_CKPT_ENV: ant (default) or pusht
m = torch.load(f"{s}/{src}_object.ckpt", map_location="cpu", weights_only=False)
if isinstance(d, str) and d == "free": pass                                                            # free (Nov 3): the duration head chooses; a plain copy under the twin name
elif isinstance(d, str) and d.startswith("min"): m.get_level(m.num_levels).min_dur = int(d[3:])        # e.g. min2: head-chosen durations floored at 2
else:
    for L in (range(2, m.num_levels + 1) if os.environ.get("FD_ALL") else [m.num_levels]):   # FD_ALL=1: every segmented upper level (Oct 26, all-levels-random arms)
        if hasattr(m.get_level(L), "seg_d_max"): m.get_level(L).force_dur = d
torch.save(m, f"{t}/{dst}_object.ckpt"); shutil.copy(f"{s}/normalizer.pt", t); shutil.copy(f"{s}/config.yaml", t); open(f"{t}/DONE", "w").write(f"forced duration {d} from {src}\n")
print("saved", f"{t}/{dst}_object.ckpt")
