"""Dec 9. Checks that a trained two-level object really sits on the frozen residual lower level.

usage: python verify_rlb.py LOWER_OBJECT|hash=<16 hex>  OBJECT:KIND [OBJECT:KIND ...]      KIND = resid | plain (what level 2 must be)

For every OBJECT: (1) the sha256 over level 1's state_dict (names, dtypes, shapes, bytes) equals the lower level's; (2) level 1 is
factored with mode resid on the embedded action (the residual lower level); (3) level 2 is factored resid if KIND = resid, not factored
if KIND = plain. Prints one line per object and exits 1 if any check fails."""
import hashlib, os, sys
sys.path.insert(0, os.environ.get("HJEPA_CODE", os.getcwd()))   # the pickled objects need h_jepa's modules (models.*); the jobs run from $R/h_jepa
import torch


def sd_hash(module):
    h = hashlib.sha256(); n = 0
    for k, t in sorted(module.state_dict().items()):
        t = t.detach().cpu().contiguous(); n += t.numel()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        if t.numel(): h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16], n


def lvl(m, L):
    return m.get_level(L) if hasattr(m, "get_level") else m.jepas[L - 1]


def fac(j):
    return dict(factored=bool(getattr(j, "factored", False)), mode=getattr(j, "factored_mode", "full"),
                on_embed=bool(getattr(j, "factored_on_embed", False)), lam=getattr(j, "factored_lambda", None))


def main():
    ref_path, items = sys.argv[1], sys.argv[2:]
    if ref_path.startswith("hash="):       # Torch side: the lower level stays on Bursting; its hash comes from the VERIFY file written there
        rh, rn, rf = ref_path[5:], 0, dict(factored=True, mode="resid", on_embed=True, lam=None)
        print(f"LOWER recorded hash {rh} (residual checked on Bursting)", flush=True)
    else:
        ref = torch.load(ref_path, map_location="cpu", weights_only=False)
        rh, rn = sd_hash(lvl(ref, 1)); rf = fac(lvl(ref, 1))
        print(f"LOWER {ref_path}: levels {getattr(ref, 'num_levels', '?')}, level-1 hash {rh} ({rn} numbers), level 1 {rf}", flush=True)
    ok_all = rf["factored"] and rf["mode"] == "resid" and rf["on_embed"]
    if not ok_all: print("FAIL the lower level itself is not residual", flush=True)
    for it in items:
        path, kind = it.rsplit(":", 1)
        m = torch.load(path, map_location="cpu", weights_only=False)
        h1, _ = sd_hash(lvl(m, 1)); f1 = fac(lvl(m, 1)); j2 = lvl(m, 2); f2 = fac(j2)
        same = h1 == rh
        l1_ok = f1["factored"] and f1["mode"] == "resid" and f1["on_embed"]
        l2_ok = (f2["factored"] and f2["mode"] == "resid") if kind == "resid" else (not f2["factored"])
        frozen = all(not p.requires_grad for p in lvl(m, 1).parameters())
        ok = same and l1_ok and l2_ok and getattr(m, "num_levels", 2) == 2
        ok_all &= ok
        seg = {k: getattr(j2, k) for k in ("seg_d_min", "seg_d_max", "force_dur") if hasattr(j2, k)}
        print(f"{'OK  ' if ok else 'FAIL'} {path}: level-1 hash {h1} ({'equal to' if same else 'DIFFERENT FROM'} the lower level), "
              f"level 1 mode={f1['mode']} on_embed={f1['on_embed']} requires_grad={'none' if frozen else 'SOME'}; "
              f"level 2 factored={f2['factored']} mode={f2['mode']} lam={f2['lam']} (want {kind}) {seg}", flush=True)
    print("VERIFY " + ("PASS" if ok_all else "FAIL"), flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
