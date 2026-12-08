"""M3 direct coverage measures (Nov 2).  usage: diag_coverage.py ENV ARM [ARM ...]   (level 2 on the level-1 validation cache)
For each arm, in its own level-2 embedding, teacher-forced one-step error relative to the no-change baseline (as diag_perlength2):
  horizon coverage : relative error by true segment length 1, 2, 3 on a common uniform random-length table;
  phase coverage   : relative error of length-2 segments that start at even vs odd level-1 steps (a fixed stride of 2 trains only on even starts);
  event alignment  : FourRoom only. Share of the arm's final training boundaries that fall within +-2 level-1 steps of a door crossing
                     (the agent crosses the wall line x = 112 or y = 112), next to the same share for a fixed-stride-2 table and a
                     uniform random table on the same episodes (the null rates).
Merges into results/diag/coverage.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env = sys.argv[1]; arms = sys.argv[2:]
CACHE = {"ant": "l1_val.pt", "pusht": "pusht_l1_val.pt", "fourroom": "fourroom_l1_val.pt", "cube": "cube_l1_val.pt"}[env]
vc = Cache(f"{H}/l3cache/{CACHE}", dev); n_steps = {e: vc.T2[e] for e in vc.eps}
uni = BoundaryTable.random_lengths(n_steps, {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, 123)
def strided(offset): return BoundaryTable({e: np.arange(offset, T, 2) for e, T in n_steps.items()}, n_steps, dict(mode="fixed", stride=2, offset=offset))
out = f"{H}/results/diag/coverage.json"; rep = json.load(open(out)) if os.path.exists(out) else {}

def reach(j, table, d_max):
    """Length-2 segments: ||predicted displacement|| / ||true displacement||, mean over segments (1 = right reach; <1 under-reach; >1 over-reach)."""
    starts, lens = table_items(table, vc, 10); keep = (lens <= d_max).all(1); starts, lens = starts[keep], lens[keep]
    num, den = [], []
    with torch.no_grad():
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 10); h, c, _ = segment_states_and_actions(j, emb, act, lens[i:i + 2048], d_max)
            pred = j.predict(h[:, :3], c[:, :3]); num.append((pred - h[:, :3]).norm(dim=-1).float().cpu()); den.append((h[:, 1:4] - h[:, :3]).norm(dim=-1).float().cpu())
    num, den, L = torch.cat(num), torch.cat(den), lens.cpu()
    m = L == 2; return float((num[m] / den[m].clamp_min(1e-8)).mean()), int(m.sum())

def rel_err(j, table, d_max, by_len=True):
    starts, lens = table_items(table, vc, 10); keep = (lens <= d_max).all(1); starts, lens = starts[keep], lens[keep]
    errs, bases = [], []
    with torch.no_grad():
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 10); h, c, _ = segment_states_and_actions(j, emb, act, lens[i:i + 2048], d_max)
            errs.append(((j.predict(h[:, :3], c[:, :3]) - h[:, 1:4]) ** 2).mean(-1).float().cpu()); bases.append(((h[:, 1:4] - h[:, :3]) ** 2).mean(-1).float().cpu())
    err, base, L = torch.cat(errs), torch.cat(bases), lens.cpu()                      # (B, 3): the true length of each predicted step
    if not by_len: return float(err.mean() / base.mean()), int(err.numel())
    return {int(k): float(err[L == k].mean() / base[L == k].mean()) for k in range(1, d_max + 1) if (L == k).any()}

def door_events():
    """FourRoom training set: per episode, the level-1 steps at which the agent crosses x = 112 or y = 112."""
    import h5py
    f = h5py.File(f"{H}/fourroom_tp35_d1.h5", "r"); xy = f["xy"][:]; off = f["ep_offset"][:]; ln = f["ep_len"][:]
    ev = {}
    for e in range(len(off)):
        p = xy[off[e]: off[e] + ln[e]]; cx = np.sign(p[:, 0] - 112); cy = np.sign(p[:, 1] - 112)
        ev[e] = np.where((cx[1:] != cx[:-1]) | (cy[1:] != cy[:-1]))[0] + 1
    return ev

def align(table, events, w=2):
    hit = tot = 0
    for e, b in table.bounds.items():
        if e not in events: continue
        ev = events[e]
        if len(ev) == 0: tot += len(b); continue
        d = np.abs(b[:, None] - ev[None, :]).min(1); hit += int((d <= w).sum()); tot += len(b)
    return hit / max(tot, 1), tot

events = door_events() if env == "fourroom" else None
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    r = {"env": env, "horizon_rel_err": rel_err(j, uni, d_max)}
    rr, nr = reach(j, uni, d_max); r["reach_len2"] = {"pred_over_true": rr, "n": nr}
    ev_even, n_even = rel_err(j, strided(0), d_max, by_len=False); ev_odd, n_odd = rel_err(j, strided(1), d_max, by_len=False)
    r["phase_rel_err"] = {"even_start": ev_even, "odd_start": ev_odd, "odd_over_even": ev_odd / ev_even, "n": [n_even, n_odd]}
    st = f"{H}/ckpts/{env}/{arm}/seed42/segments"; tabs = sorted(f for f in os.listdir(st) if f.startswith("table_after_ep")) or sorted(f for f in os.listdir(st) if f.startswith("table_ep"))
    if events is not None and tabs:
        tr = BoundaryTable.load(f"{st}/{tabs[-1]}"); eps_tr = {e: tr.n_steps[e] for e in tr.bounds}
        a_arm, n_arm = align(tr, events); a_fix, _ = align(BoundaryTable({e: np.arange(0, T, 2) for e, T in eps_tr.items()}, eps_tr), events)
        a_uni, _ = align(BoundaryTable.random_lengths(eps_tr, {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, 7), events)
        r["door_alignment"] = {"arm": a_arm, "fixed2_null": a_fix, "uniform_null": a_uni, "n_boundaries": n_arm, "table": tabs[-1]}
    rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps(r), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved")
