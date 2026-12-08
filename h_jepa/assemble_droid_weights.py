"""DROID joint-training control (Oct 28): build a Lightning weights checkpoint for main_hjepa from the authors' released DROID 2-level object
checkpoint, optionally dropping level 2 so it starts fresh.
usage: assemble_droid_weights.py NEW_NAME [--fresh-l2]   -> ckpts/droid/NEW_NAME/seed42/NEW_NAME_weights.ckpt (+ normalizer.pt copied)
main_hjepa loads <run_dir>/<name>_weights.ckpt in-process at start (strict unless HJEPA_LOAD_NONSTRICT=1)."""
import os, sys, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l3_cache import load_train_config
from hjepa_utils import create_world_model
H = os.environ["HJEPA_HOME"]; new = sys.argv[1]; fresh = "--fresh-l2" in sys.argv
src = f"{H}/ckpts/droid/droid_hjepa_l2/seed1"
obj = torch.load(f"{src}/droid_hjepa_l2_object.ckpt", map_location="cpu", weights_only=False)
wm = create_world_model(load_train_config("droid_hjepa_l2"))[0]
for L in range(1, wm.num_levels + 1):
    if fresh and L == 2: continue
    r = wm.get_level(L).load_state_dict(obj.get_level(L).state_dict(), strict=True); print(f"level {L}: loaded from the authors' checkpoint")
sd = {"model." + k: v for k, v in wm.state_dict().items()}
if fresh: sd = {k: v for k, v in sd.items() if not k.startswith("model.jepas.1.")}
out = f"{H}/ckpts/droid/{new}/seed42"; os.makedirs(out, exist_ok=True)
torch.save({"state_dict": sd, "pytorch-lightning_version": "2.6.6", "hyper_parameters": {}}, f"{out}/{new}_weights.ckpt"); shutil.copy(f"{src}/normalizer.pt", out)
print(f"wrote {out}/{new}_weights.ckpt: {len(sd)} tensors" + (" (level 2 left fresh)" if fresh else ""))
