"""Dec 5: why does the planner's goal distance flatten with range?  CPU only, held-out training data only.
For level-2 states of held-out training windows with known positions (xy), take pairs of states and bin them by their POSITION distance.
Per bin: median state-space distance / the median distance of random pairs (1.0 = as far apart as two unrelated states).
  same_place   pairs from DIFFERENT episodes less than 0.25 typical moves apart in position (same place, different moment)
  bins         position distance in typical moves per segment: 0-0.5, 0.5-1, 1-2, 2-3, 3-5, 5-8, 8+
If same_place is already near 1.0, most of the state is not position (pose, speed, distractors), so distance to the goal says little
about how far away the goal is.  If the curve rises and then flattens, the distance saturates with range.
Usage: diag_goaldist.py <env> <arm> ..."""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); NSEG = 4
CF = {"ant": ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5"), "fourroom": ("fourroom_l1_val.pt", "fourroom_tp35_d1_val.h5")}[env]
vc = Cache(f"{H}/l3cache/{CF[0]}", "cpu"); f = h5py.File(f"{H}/{CF[1]}", "r"); XY = torch.tensor(f["xy"][:], dtype=torch.float32); EP_OFF = f["ep_offset"][:]; EP_LEN = f["ep_len"][:]
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]
it = []
for e in eps:
    ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
    for k in rng.choice(ks, min(3, len(ks)), replace=False): it.append((e, int(k)))
rng.shuffle(it); it = it[:3000]
xy = torch.stack([XY[torch.as_tensor(EP_OFF[e] + (k + 2 * np.arange(NSEG + 1)) * (EP_LEN[e] // vc.T2[e]))] for e, k in it])   # (n, 5, 2)
epi = torch.tensor([e for e, _ in it]).repeat_interleave(NSEG + 1)
st = torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long)
out = f"{H}/results/diag/goaldist_{env}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    with torch.no_grad():
        hs = []
        for c in range(0, len(st), 500):
            e2, a2 = vc.span(st[c:c + 500], 2 * NSEG + 2); h, _, _ = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max); hs.append(h.float())
        h = torch.cat(hs).reshape(-1, hs[0].shape[-1]); p = xy.reshape(-1, 2)
    typ = float((xy[:, 1:] - xy[:, :-1]).norm(dim=-1).median())
    g = torch.Generator().manual_seed(0); n = len(h); i = torch.randint(0, n, (400000,), generator=g); k = torch.randint(0, n, (400000,), generator=g)
    keep = epi[i] != epi[k]; i, k = i[keep], k[keep]
    dz = (h[i] - h[k]).norm(dim=-1); dp = (p[i] - p[k]).norm(dim=-1) / typ; base = float(dz.median())
    r = {"typical_move_xy": typ, "random_pair_dist": base, "n_pairs": int(len(i))}
    sp = dp < 0.25; r["same_place"] = float(dz[sp].median() / base) if sp.sum() > 20 else None; r["same_place_n"] = int(sp.sum())
    edges = [0, 0.5, 1, 2, 3, 5, 8, 1e9]; r["bins"] = {}
    for a_, b_ in zip(edges[:-1], edges[1:]):
        mk = (dp >= a_) & (dp < b_)
        if mk.sum() > 20: r["bins"]["%g-%g" % (a_, b_ if b_ < 1e8 else 99)] = [float(dz[mk].median() / base), int(mk.sum())]
    rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("saved", arm, json.dumps(r)[:600], flush=True)
print("done", flush=True)
