"""Control for the residual designs: an existing frozen-base level-3 model re-planned in the explicit lower-action space (no residual).
Usage: HJEPA_HOME=... python make_explicit_control.py <src run> <dst run> <held length>"""
import os, shutil, sys, torch
src, dst, d = sys.argv[1], sys.argv[2], int(sys.argv[3]); H = os.environ["HJEPA_HOME"]; E = os.environ.get("HJEPA_CKPT_ENV", "ant")
s, t = f"{H}/ckpts/{E}/{src}/seed42", f"{H}/ckpts/{E}/{dst}/seed42"; os.makedirs(t, exist_ok=True)
m = torch.load(f"{s}/{src}_object.ckpt", map_location="cpu", weights_only=False); L = m.num_levels; j = m.get_level(L); lower = m.get_level(L - 1)
j.configure_explicit_lower_actions(lower, mode="none"); j.force_dur = d
q = lower.get_latent_action_queue(); idx = torch.randint(q.shape[0], (4000, int(j.seg_d_max))); j.explicit_queue = q[idx].reshape(4000, -1).float()
torch.save(m, f"{t}/{dst}_object.ckpt"); shutil.copy(f"{s}/normalizer.pt", t); shutil.copy(f"{s}/config.yaml", t); open(f"{t}/DONE", "w").write(f"explicit-plan control of {src}, held {d}\n")
print("saved", f"{t}/{dst}_object.ckpt", "queue", tuple(j.explicit_queue.shape))
