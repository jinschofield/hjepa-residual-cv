"""Nov 29: why does the duration head help?  CPU only.  Variable-length level-2 models, with and without the head.
On unseen segments of true length 1, 2 and 3, with the planner's regime (duration embedding HELD at 2):
  probe   can the length be read from the 4-d action code alone (linear probe, held-out accuracy)
  size    imagined move size / real move size, per true length (1.0 = the code alone carries how far the move goes)
  miss    squared distance from the imagined to the true next state / squared real move, per true length
  dursens how far the imagined state moves when only the duration embedding changes from 1 to 3, in real moves
  reach   2nd, 50th and 98th percentile of the imagined move size over real codes, in median real length-2 moves
Usage: diag_durmech.py <env> <arm> [<arm> ...]"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; arms = sys.argv[2:]; torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", "cpu")
n_steps = {e: vc.T2[e] for e in vc.eps}; tab = BoundaryTable.random_lengths(n_steps, {1: 0.34, 2: 0.33, 3: 0.33}, 123)
out = f"{H}/results/diag/durmech_{env}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
        if d_max < 3: print("skip (one length)", arm, flush=True); continue
        span = 1 + 3 * d_max; starts, lens = table_items(tab, vc, span); sel = torch.randperm(len(starts))[:6000]; starts, lens = starts[sel], lens[sel]
        with torch.no_grad():
            emb, act = vc.span(starts, span); h, _, lat = segment_states_and_actions(j, emb, act, lens, d_max)
            h0, h1, a, L = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float(), lens[:, 0]
            def step(hh, aa, dur):
                d = j.dur_embed(torch.full((hh.shape[0], 1, 1), dur / d_max)).float() if not torch.is_tensor(dur) else j.dur_embed((dur.float() / d_max)[:, None, None]).float()
                return j.predict(hh[:, None], j.action_embed(aa[:, None]).float() + d)[:, 0].float()
            p2, pT, p1, p3 = step(h0, a, 2.0), step(h0, a, L), step(h0, a, 1.0), step(h0, a, 3.0)
            real = (h1 - h0).norm(dim=1).clamp_min(1e-6); med2 = float(real[L == 2].median())
            r = {"n": int(L.numel()), "hist": {int(k): int((L == k).sum()) for k in (1, 2, 3)}, "real_move_by_len": {int(k): float(real[L == k].median()) for k in (1, 2, 3)}}
            for name, p in (("held2", p2), ("true_dur", pT)):
                r[name] = {"size": {int(k): float(((p - h0).norm(dim=1) / real)[L == k].median()) for k in (1, 2, 3)},
                           "move": {int(k): float((p - h0).norm(dim=1)[L == k].median() / med2) for k in (1, 2, 3)},
                           "miss": {int(k): float((((p - h1) ** 2).sum(1) / real ** 2)[L == k].median()) for k in (1, 2, 3)}}
            r["dursens"] = float(((p3 - p1).norm(dim=1) / real).median())
            mv = (p2 - h0).norm(dim=1) / med2; r["reach_held2"] = [float(mv.quantile(q)) for q in (0.02, 0.5, 0.98)]
            if hasattr(j, "dur_head") and j.dur_head is not None:
                try:
                    lg = j.dur_head(torch.cat([h0, j.action_embed(a[:, None])[:, 0].float()], -1)); r["head_acc"] = float((lg.argmax(-1) + int(j.seg_d_min) == L).float().mean())
                except Exception as ex: r["head_acc"] = f"ERR {ex}"
        X = torch.cat([a, torch.ones(a.shape[0], 1)], 1); y = (L - 1).long(); n = X.shape[0]; tr = torch.arange(n) < int(0.7 * n)
        W = torch.zeros(X.shape[1], 3, requires_grad=True); opt = torch.optim.LBFGS([W], max_iter=300)
        mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6); sd[-1] = 1.0; mu[-1] = 0.0; Xn = (X - mu) / sd
        def closure():
            opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Xn[tr] @ W, y[tr]); loss.backward(); return loss
        opt.step(closure)
        r["probe_len_acc"] = float(((Xn[~tr] @ W).argmax(-1) == y[~tr]).float().mean()); r["majority"] = float(torch.bincount(y[~tr]).max() / (~tr).sum())
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("saved", arm, json.dumps(r)[:600], flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex), traceback.format_exc()[-600:], flush=True)
