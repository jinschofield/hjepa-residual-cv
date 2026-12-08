"""Dec 7: what do the planner's start mean, start-noise size and clip box look like with ALL stored latent actions against LENGTH-2 ones only, and does the
length loss separate the latent actions of different lengths?  CPU, nothing trained; training segments only.
Per arm, in the model's own latent-action space:
 ALL   = the planner's stored set (model.get_latent_action_queue(), the queue the evaluation uses).  The planner's recipe (stable_worldmodel/solver/gd.py):
         mean = queue.mean(0); std = queue.std(0, unbiased=False).clamp_min(1e-4) per dimension; box = 2% and 98% quantiles per dimension.
 LEN2  = the length-2-only set of the q2 runs: ckpts/<env>/<arm>/seed42/len2_queue.pt if save_len2_queue.py already wrote it, else the same recipe run here
         (training episodes shuffled with numpy seed 0, two starts per episode, 4 segments of length 2 each, as many latent actions as the stored queue holds).
 labelled segments = training windows cut at every length the model was trained on (plain: length 2 only); statistics on all of them, 200 per length stored.
Stats: noise_ratio = RMS over dimensions of std_ALL / std_LEN2; mean_shift = RMS over dimensions of |mean_ALL - mean_LEN2| / std_LEN2;
box_ratio = mean over dimensions of width_ALL / width_LEN2; between_share = between-length variance / total variance of the labelled segments;
gap = RMS over dimensions of (mean of length 1 - mean of the longest length) / within-length std.
Picture: the two dimensions with the largest between / within variance ratio (plain: the two with the largest variance), raw values.
usage: diag_qviz.py ENV [ARM ...]      QV_QUICK=1 (small pass, writes qviz_<env>_quick.json)"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; QUICK = bool(int(os.environ.get("QV_QUICK", 0))); torch.manual_seed(0); pre = "" if env == "ant" else env + "_"
arms = sys.argv[2:] or [pre + a for a in ("l2o_fixed2", "l2o_fixed2_ts43", "l2o_fixed2_ts44", "l2o_rand_uni_nd", "l2o_rand_uni_nd_ts43", "l2o_rand_uni_nd_ts44", "l2o_rand_uni", "l2o_rand_uni_ts43", "l2o_rand_uni_ts44")]
tc = Cache(f"{H}/l3cache/{ {'ant': 'l1_train.pt'}.get(env, env + '_l1_train.pt') }", "cpu"); out = f"{H}/results/diag/qviz_{env}{'_quick' if QUICK else ''}.json"; rep = {}
rl = lambda t: [round(float(x), 5) for x in t]; rms = lambda x: float(x.pow(2).mean().sqrt()); NSEG = 4
g0 = torch.Generator().manual_seed(0); epsub = [tc.eps[i] for i in torch.randperm(len(tc.eps), generator=g0)[: 40 if QUICK else 400].tolist()]
t1 = BoundaryTable.fixed({e: tc.T2[e] for e in epsub}, 1); Kc = 4; ts_, _ = table_items(t1, tc, 1 + Kc * 3, n_segments=Kc); ti = torch.randperm(ts_.numel(), generator=g0)[: 200 if QUICK else 1500]; temb, tact = tc.span(ts_[ti], 1 + Kc * 3)
def len2_set(j, d_max, n):
    """The recipe of save_len2_queue.py."""
    rng = np.random.default_rng(0); eps = [e for e in tc.eps if tc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); it = []
    for e in eps:
        ks = np.arange(0, tc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(2, len(ks)), replace=False): it.append(tc.off[e] + int(k))
        if len(it) * NSEG >= n: break
    st = torch.as_tensor(it, dtype=torch.long); codes = []
    with torch.no_grad():
        for c in range(0, len(st), 500):
            e2, a2 = tc.span(st[c:c + 500], 2 * NSEG + 2); _, _, la = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max); codes.append(la.float().reshape(-1, la.shape[-1]))
    return torch.cat(codes)[:n]
def planner_stats(q): return q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max, d_min = int(j.seg_d_max), int(j.seg_d_min); Ls = list(range(d_min, d_max + 1))
    kind = "no length loss" if "_nd" in arm else ("plain" if "fixed2" in arm else "length loss")
    q = j.get_latent_action_queue().detach().float(); A = q.shape[-1]; n = 400 if QUICK else int(q.shape[0])
    p2 = f"{H}/ckpts/{env}/{arm}/seed42/len2_queue.pt"; built = len2_set(j, d_max, n)
    if os.path.exists(p2) and not QUICK:
        q2 = torch.load(p2, map_location="cpu", weights_only=False)["codes"].float(); src = "len2_queue.pt (used by the q2 runs)"; chk = float((planner_stats(q2)[1] / planner_stats(built)[1]).log().abs().max())
    else: q2, src, chk = built, "recipe of save_len2_queue.py, run here", None
    mA, sA, loA, hiA = planner_stats(q); m2, s2, lo2, hi2 = planner_stats(q2); cls = {}
    with torch.no_grad():
        for L in Ls:
            _, _, aL = segment_states_and_actions(j, temb, tact, torch.full((ti.numel(), Kc), L, dtype=torch.long), d_max); cls[L] = aL.float().reshape(-1, A)
    mu = {L: cls[L].mean(0) for L in Ls}; mbar = torch.stack([mu[L] for L in Ls]).mean(0); wv = torch.stack([cls[L].var(0, unbiased=False) for L in Ls]).mean(0); bv = torch.stack([(mu[L] - mbar).pow(2) for L in Ls]).mean(0)
    multi = len(Ls) > 1; sep = bv / wv.clamp_min(1e-12); dims = (sep if multi else sA.pow(2)).argsort(descending=True)[:2].sort().values.tolist(); dx, dy = dims
    gp = torch.Generator().manual_seed(1); pts = []
    for L in Ls:
        pk = cls[L][torch.randperm(len(cls[L]), generator=gp)[:200]]; pts += [[round(float(a[dx]), 4), round(float(a[dy]), 4), int(L)] for a in pk]
    sub = lambda x: [[round(float(a[dx]), 4), round(float(a[dy]), 4)] for a in x[torch.randperm(len(x), generator=gp)[:200]]]
    r = {"kind": kind, "A": int(A), "lengths": Ls, "queue_n": int(q.shape[0]), "len2_n": int(q2.shape[0]), "len2_source": src, "len2_file_vs_recipe_max_abs_log_std_ratio": chk,
         "noise_ratio": round(rms(sA / s2), 4), "mean_shift": round(rms((mA - m2).abs() / s2), 4), "box_ratio": round(float(((hiA - loA) / (hi2 - lo2)).mean()), 4),
         "between_share": (round(float(bv.sum() / (bv.sum() + wv.sum())), 4) if multi else None), "gap": (round(rms((mu[Ls[0]] - mu[Ls[-1]]) / wv.sqrt()), 4) if multi else None),
         "per_dim": {"noise_ratio": rl(sA / s2), "mean_shift": rl((mA - m2).abs() / s2), "box_ratio": rl((hiA - loA) / (hi2 - lo2)), "between_over_within": rl(sep) if multi else None,
                     "std_all": rl(sA), "std_len2": rl(s2), "mean_all": rl(mA), "mean_len2": rl(m2), "box_all_lo": rl(loA), "box_all_hi": rl(hiA), "box_len2_lo": rl(lo2), "box_len2_hi": rl(hi2),
                     "width_all": rl(hiA - loA), "width_len2": rl(hi2 - lo2), "within_std": rl(wv.sqrt()), "class_means": {str(L): rl(mu[L]) for L in Ls}},
         "dims": dims, "pts": pts, "pts_all": sub(q), "pts_len2": sub(q2), "mean_all": rl(mA[dims]), "mean_len2": rl(m2[dims]), "box_all": rl([loA[dx], hiA[dx], loA[dy], hiA[dy]]),
         "box_len2": rl([lo2[dx], hi2[dx], lo2[dy], hi2[dy]]), "std_all": rl(sA[dims]), "std_len2": rl(s2[dims]), "class_means_2d": {str(L): rl(mu[L][dims]) for L in Ls},
         "share_of_len2_inside_box_all": round(float(((q2 >= loA) & (q2 <= hiA)).all(1).float().mean()), 4), "share_of_all_inside_box_len2": round(float(((q >= lo2) & (q <= hi2)).all(1).float().mean()), 4)}
    rep[arm] = r; json.dump(rep, open(out, "w")); f = lambda v: "   -  " if v is None else f"{v:6.2f}"
    print(f"{arm:34s} {kind:15s} noise_ratio {f(r['noise_ratio'])} mean_shift {f(r['mean_shift'])} box_ratio {f(r['box_ratio'])} between_share {f(r['between_share'])} gap {f(r['gap'])} dims {dims} len2 inside box_all {r['share_of_len2_inside_box_all']:.2f} all inside box_len2 {r['share_of_all_inside_box_len2']:.2f} | {src} chk {chk}", flush=True)
print("done", out, flush=True)
