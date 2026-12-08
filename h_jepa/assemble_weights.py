"""Staged experiment (Oct 26): build a Lightning weights checkpoint for joint fine-tuning from the lower levels of one run and the level-3
module of another.  usage: assemble_weights.py LOWER_RUN L3_RUN NEW_NAME   (all under ckpts/ant; LOWER_RUN needs lightning_resume/last.ckpt,
L3_RUN its <name>_object.ckpt).  Writes ckpts/ant/NEW_NAME/seed42/NEW_NAME_weights.ckpt, which main_hjepa loads with weights_only=True."""
import os, sys, torch
H = os.environ["HJEPA_HOME"]; low, l3, new = sys.argv[1:4]; cfg_name = sys.argv[4] if len(sys.argv) > 4 else None
ck = torch.load(f"{H}/ckpts/ant/{low}/seed42/lightning_resume/last.ckpt", map_location="cpu", weights_only=False); sd = dict(ck["state_dict"])
obj = torch.load(f"{H}/ckpts/ant/{l3}/seed42/{l3}_object.ckpt", map_location="cpu", weights_only=False); l3sd = obj.get_level(3).state_dict()
old3 = {k for k in sd if k.startswith("model.jepas.2.")}; new3 = {"model.jepas.2." + k: v for k, v in l3sd.items()}
assert old3 == set(new3), (sorted(old3 - set(new3))[:5], sorted(set(new3) - old3)[:5])
sd.update(new3); same = sum(torch.equal(sd[k], ck["state_dict"][k]) for k in sd if not k.startswith("model.jepas.2."))
if cfg_name:   # the target architecture differs (e.g. segmented level 1 / level 2): keep only the tensors whose name and shape it has; the rest start fresh
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from l3_cache import load_train_config; from hjepa_utils import create_world_model
    target = create_world_model(load_train_config(cfg_name))[0].state_dict()
    kept, dropped = {}, []
    for k, v in sd.items():
        t = target.get(k[len("model."):]) if k.startswith("model.") else None
        (kept.__setitem__(k, v) if (t is not None and tuple(t.shape) == tuple(v.shape)) else dropped.append(k))
    missing = [k for k in target if "model." + k not in kept]
    print(f"target {cfg_name}: kept {len(kept)} tensors, dropped {len(dropped)} (shape/name mismatch): {dropped[:8]}{' ...' if len(dropped) > 8 else ''}; {len(missing)} target tensors start fresh: {missing[:6]}{' ...' if len(missing) > 6 else ''}")
    sd = kept
out = f"{H}/ckpts/ant/{new}/seed42"; os.makedirs(out, exist_ok=True)
torch.save({"state_dict": sd, "pytorch-lightning_version": ck.get("pytorch-lightning_version", "2.6.6"), "hyper_parameters": ck.get("hyper_parameters", {})}, f"{out}/{new}_weights.ckpt")
print(f"wrote {out}/{new}_weights.ckpt: levels 1-2 from {low} ({same} tensors unchanged), level 3 from {l3} ({len(new3)} tensors)")
