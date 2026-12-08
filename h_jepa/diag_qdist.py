"""Dec 6: how far is the search's starting point (queue mean, and queue mean + noise) from any real latent action, and how big is the imagined move there?
CPU, nothing trained, validation states only for measuring.  Distances are RMS over dimensions in queue-std units (1 = one std in every dimension).
  A                    latent action dimensions
  mean_to_nearest      distance from the queue mean to the nearest queue entry
  start_to_nearest     median distance from a start (queue mean + noise of 1 std) to its nearest queue entry
  real_to_nearest      median distance from a queue entry to its nearest OTHER queue entry (how dense the real latent actions are)
  real_to_mean         median distance from a queue entry to the queue mean
  step_*               median imagined move (length input held at 2; unit = median true length-2 step) on validation states for: the true latent action,
                       a real latent action taken from another place in the queue (step_other_real), the queue mean, the queue entry nearest the mean, a start
usage: diag_qdist.py ENV TAG ARM [ARM ...]    LM_QUICK=1"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0); QUICK = bool(int(os.environ.get("LM_QUICK", 0))); K = 8
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
out = f"{H}/results/diag/qdist_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().nanmedian()); nrm = lambda x: x.norm(dim=-1); rnd = lambda v: round(float(v), 4)
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    for p in m.parameters(): p.requires_grad_(False)
    de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
    def step(z_, a_):
        e_ = j.predict(z_[:, None], j.action_embed(a_[:, None]).float() + de2)[:, 0]
        if fact: e_ = j.factored_combine(z_[:, None], a_[:, None], torch.full((z_.shape[0], 1), 2.0), e_[:, None])[:, 0]
        return nrm(e_ - z_)
    starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K); idx = torch.randperm(starts.numel(), generator=torch.Generator().manual_seed(0))[:60 if QUICK else 400]
    emb, act = vc.span(starts[idx], 1 + K * 2)
    with torch.no_grad(): hW, _, aW = segment_states_and_actions(j, emb, act, lens[idx], d_max)
    hW, aW = hW.float(), aW.float(); A = aW.shape[-1]; st = float(nrm(hW[:, 1:] - hW[:, :-1]).median()); z, a0 = hW[:, 0], aW[:, 0]; n = z.shape[0]
    q = j.latent_action_queue.detach().float().reshape(-1, A); qm, qs = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4); lo, hi = torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
    qz = (q - qm) / qs; rms = lambda d_: d_ / A ** 0.5; g = torch.Generator().manual_seed(3)
    dmean = rms(nrm(qz)); near = q[dmean.argmin()]; sub = qz[torch.randperm(len(qz), generator=g)[:1000]]; dd = rms(torch.cdist(sub, qz)); dd[dd < 1e-6] = float("inf")
    sa = (qm + torch.randn(n, A, generator=g) * qs).clamp(lo, hi); ds = rms(torch.cdist((sa - qm) / qs, qz)).min(1).values; oth = q[torch.randint(len(q), (n,), generator=g)]
    with torch.no_grad():
        r = {"A": int(A), "queue_n": int(len(q)), "mean_to_nearest": rnd(dmean.min()), "start_to_nearest": rnd(md(ds)), "real_to_nearest": rnd(md(dd.min(1).values)), "real_to_mean": rnd(md(dmean)),
             "step_true": rnd(md(step(z, a0)) / st), "step_other_real": rnd(md(step(z, oth)) / st), "step_queue_mean": rnd(md(step(z, qm.expand_as(a0))) / st),
             "step_nearest_to_mean": rnd(md(step(z, near.expand_as(a0))) / st), "step_start": rnd(md(step(z, sa)) / st)}
    rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print(arm, json.dumps(r), flush=True)
print("done", flush=True)
