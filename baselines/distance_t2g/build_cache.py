"""Dec 11: level-2 latents of a frozen PLAIN H-JEPA (<env>_l2o_fixed2, AntMaze unprefixed) at EVERY level-1 step of a split, as the
planner sees them: h_t = level-2 encoder(level-1 state t) (window 1; the same call as models/jepa.py segment_states_and_actions and
fit_posprobe.py).  Input: the level-1 cache that the l2o models were trained on ($H/l3cache/l1_{train,val}.pt for AntMaze,
fourroom_l1_{train,val}.pt for FourRoom; the training split for fitting heads, the validation split only for scoring).
Also checks that the planner's twin (<model>_fd2) has the same level-2 encoder (hash) as the model, so heads fitted here apply to it.

  python build_cache.py --model <obj.ckpt> --twin <fd2 obj.ckpt> --l1 <l1 cache> --out <out.pt> [--max_episodes N] [--device cuda]
Output: {eps, T, offsets, z (N, D2) fp16, D, enc_hash, model, l1_cache}."""
import argparse, hashlib, os, sys, time
import numpy as np, torch
HJ = os.environ.get("HJEPA_CODE", "/scratch/js16012/H-JEPA_official/h_jepa"); sys.path.insert(0, HJ)


def enc_hash(level2):
    h = hashlib.md5()
    for k, v in sorted(level2.encoder.state_dict().items()): h.update(k.encode()); h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--twin", default=None)
    ap.add_argument("--l1", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max_episodes", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--chunk", type=int, default=8192)
    a = ap.parse_args(); torch.set_grad_enabled(False); t0 = time.time()
    j = torch.load(a.model, map_location="cpu", weights_only=False).eval().get_level(2); hsh = enc_hash(j)
    if a.twin:
        jt = torch.load(a.twin, map_location="cpu", weights_only=False).eval().get_level(2); ht = enc_hash(jt); del jt
        assert ht == hsh, f"twin level-2 encoder differs from the model's: {ht} vs {hsh}"
        print(f"ENC OK twin encoder hash equals model's ({hsh})", flush=True)
    j = j.to(a.device)
    d = torch.load(a.l1, map_location="cpu", weights_only=False)
    eps = [int(e) for e in d["eps"]]; T = [int(t) for t in d["T2"]]; off = [int(o) for o in d["offsets"][:-1]]
    if a.max_episodes: eps, T, off = eps[: a.max_episodes], T[: a.max_episodes], off[: a.max_episodes]
    n_tot = int(d["offsets"][len(eps)]); assert int(d["offsets"][0]) == 0 and off == [int(o) for o in d["offsets"][: len(eps)]]
    emb = d["emb"][:n_tot]; zs = []                                                                   # window 1: states are independent
    for c in range(0, n_tot, a.chunk):
        xc = emb[c : c + a.chunk].to(a.device).float()[:, None]                                        # (n, 1, D1): one state per item
        zs.append(j.encoder.encode_info({"x": xc}, key="x")["embed"].reshape(xc.shape[0], -1).half().cpu())
    z = torch.cat(zs); offsets = np.concatenate([[0], np.cumsum(T)])
    assert z.shape[0] == offsets[-1], (z.shape, offsets[-1])
    out = {"eps": np.array(eps), "T": np.array(T), "offsets": offsets, "z": z, "D": int(z.shape[1]), "enc_hash": hsh, "model": a.model, "l1_cache": a.l1}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); torch.save(out, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
    print(f"saved {a.out}: {len(eps)} episodes, {z.shape[0]} states, D {z.shape[1]}, |z| median {float(z.float().norm(dim=-1).median()):.3f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
