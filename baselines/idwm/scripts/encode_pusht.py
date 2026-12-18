"""Encode a Push-T HDF5 split (H-JEPA's pusht_expert_{train,val}.h5: pixels 224x224x3 uint8, action (N, 2), ep_offset, ep_len) into
SD-VAE latents: 224 -> 64x64 (idwm.common.to64_uint8, the same function the evaluation uses) -> posterior mean x 0.18215 -> (N, 4, 8, 8).

Resumable: latents go to <out>.lat.npy (fp16 memmap) in chunks of the file's own HDF5 chunk (100 frames); <out>.done.npy marks finished
chunks and is saved every few minutes; the final <out> (.pt) is written once every chunk is done.
Usage: encode_pusht.py --h5 $H/pusht_expert_train.h5 --out $W/latents_train.pt --vae $VAE [--act_stats other.pt] [--max_frames N]
       [--check_recon 64]  (decode 64 frames and print PSNR against the 64x64 input: checks the SD-VAE weights were loaded right)
       [--rotations 4]     ID-WM Sec 4.6: "We use the state-based PushT dataset augmented with four 90 deg rotations". Rotation k
                           (k = 0..3 quarter turns of the 64x64 image, torch.rot90) is stored as a block of whole episodes at frames
                           k*N .. (k+1)*N-1, with its actions and proprio rotated accordingly (idwm.common.rot_pusht). Action and proprio
                           statistics are computed over everything the model trains on (all rotations). Training split only."""
import argparse, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from idwm.common import to64_uint8, to_vae_input, LATENT_SCALE, rot_pusht
from idwm.sdvae import load_sd_vae

ap = argparse.ArgumentParser()
ap.add_argument("--h5", required=True); ap.add_argument("--out", required=True); ap.add_argument("--vae", required=True)
ap.add_argument("--act_stats", default=None, help="take action mean/std from this latents .pt (the training split) instead of this file")
ap.add_argument("--batch", type=int, default=1000); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--max_frames", type=int, default=0)
ap.add_argument("--check_recon", type=int, default=0); ap.add_argument("--rotations", type=int, default=1, choices=[1, 4]); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()


def _open(path):
    try:
        import hdf5plugin  # noqa: F401  (blosc filter of the H-JEPA files)
    except ImportError:
        pass
    import h5py
    return h5py.File(path, "r")


class Chunks(torch.utils.data.Dataset):
    def __init__(self, path, n, chunk, todo):
        self.path, self.n, self.chunk, self.todo, self.f = path, n, chunk, todo, None

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, i):
        if self.f is None:
            torch.set_num_threads(1); self.f = _open(self.path)
        c = int(self.todo[i]); lo, hi = c * self.chunk, min((c + 1) * self.chunk, self.n)
        x = torch.from_numpy(np.ascontiguousarray(self.f["pixels"][lo:hi])).permute(0, 3, 1, 2)
        return c, to64_uint8(x)


f = _open(a.h5)
N = int(f["pixels"].shape[0]) if not a.max_frames else min(int(f["pixels"].shape[0]), a.max_frames)
chunk = int(f["pixels"].chunks[0]) if f["pixels"].chunks else 100
off = np.asarray(f["ep_offset"][:], dtype=np.int64); ln = np.asarray(f["ep_len"][:], dtype=np.int64)
keep = off + ln <= N; off, ln = off[keep], ln[keep]
act = np.asarray(f["action"][:N], dtype=np.float32); prop = np.asarray(f["proprio"][:N], dtype=np.float32)
# layout check: every episode starts at step 0 and is one episode index throughout
ei = np.asarray(f["episode_idx"][:N]); si = np.asarray(f["step_idx"][:N])
bad = [k for k in range(len(off)) if si[off[k]] != 0 or len(np.unique(ei[off[k]: off[k] + ln[k]])) != 1]
assert not bad, f"episode layout check failed for {len(bad)} episodes, e.g. {bad[:5]}"
f.close()
print(f"{a.h5}: {N} frames, {len(off)} episodes (lengths {ln.min()}..{ln.max()}), chunk {chunk}", flush=True)

R = a.rotations
lat_path, done_path = a.out + f".lat{'' if R == 1 else f'_rot{R}'}.npy", a.out + f".done{'' if R == 1 else f'_rot{R}'}.npy"
nchunks = (N + chunk - 1) // chunk
lat = np.lib.format.open_memmap(lat_path, mode="r+" if os.path.exists(lat_path) else "w+", dtype=np.float16, shape=(R * N, 4, 8, 8))
done = np.load(done_path) if os.path.exists(done_path) else np.zeros(nchunks, dtype=bool)
todo = np.nonzero(~done)[0]
print(f"chunks: {nchunks}, already done {int(done.sum())}", flush=True)

dev = torch.device(a.device); vae = load_sd_vae(a.vae, dev)
if a.check_recon:
    g = _open(a.h5); x = to64_uint8(torch.from_numpy(np.ascontiguousarray(g["pixels"][: a.check_recon])).permute(0, 3, 1, 2)); g.close()
    xin = to_vae_input(x).to(dev); z = vae.encode_mean(xin); rec = vae.decode(z).clamp(-1, 1)
    mse = ((rec - xin) / 2).pow(2).mean().item(); psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
    print(f"RECON_CHECK frames {a.check_recon}: PSNR {psnr:.2f} dB (64x64, [0,1] scale); scaled latent std {float((z * LATENT_SCALE).std()):.3f}", flush=True)

dl = torch.utils.data.DataLoader(Chunks(a.h5, N, chunk, todo), batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=4 if a.workers else None, persistent_workers=False)
t0 = last = time.time(); n_done = 0
for c, x in dl:
    lo = c * chunk
    xd = x.to(dev, non_blocking=True)
    for k in range(R):                                   # k quarter turns of the 64x64 uint8 image (exact; Sec 4.6)
        with torch.no_grad():
            z = vae.encode_mean(to_vae_input(torch.rot90(xd, k, dims=(2, 3)) if k else xd)) * LATENT_SCALE
        lat[k * N + lo : k * N + lo + z.shape[0]] = z.half().cpu().numpy()
    done[c] = True; n_done += 1
    if time.time() - last > 180:
        lat.flush(); np.save(done_path, done); last = time.time()
        print(f"  {int(done.sum())}/{nchunks} chunks ({(time.time() - t0) / 60:.1f} min)", flush=True)
lat.flush(); np.save(done_path, done)
assert done.all(), "not every chunk was encoded"

rots = [rot_pusht(act, prop, k) for k in range(R)]
act_all = np.concatenate([r[0] for r in rots]); prop_all = np.concatenate([r[1] for r in rots])
off_all = np.concatenate([off + k * N for k in range(R)]); ln_all = np.concatenate([ln] * R)
if a.act_stats:
    s = torch.load(a.act_stats, map_location="cpu", weights_only=False); am, asd = s["act_mean"], s["act_std"]; pm, psd = s["prop_mean"], s["prop_std"]
else:
    st = lambda x: (torch.from_numpy(x.astype(np.float64).mean(0)).float(), torch.from_numpy(x.astype(np.float64).std(0)).float())
    (am, asd), (pm, psd) = st(act_all), st(prop_all)
torch.save({"lat": torch.from_numpy(np.asarray(lat)), "act": torch.from_numpy(act_all), "prop": torch.from_numpy(prop_all),
            "ep_offset": torch.from_numpy(off_all), "ep_len": torch.from_numpy(ln_all), "rotations": R,
            "act_mean": am, "act_std": asd, "prop_mean": pm, "prop_std": psd, "split": os.path.basename(a.h5), "source": os.path.abspath(a.h5),
            "vae": os.path.abspath(a.vae),
            "preprocess": "224->64 antialiased bilinear, round to uint8, [rot90 k], /127.5-1, SD-VAE posterior mean x 0.18215"}, a.out)
print(f"saved {a.out}: lat {tuple(lat.shape)} ({R} rotation(s)), std {float(np.asarray(lat[:: max(1, R * N // 20000)]).astype(np.float32).std()):.3f}; "
      f"act std {asd.tolist()}, proprio mean {pm.tolist()}; {(time.time() - t0) / 60:.1f} min", flush=True)
