"""Stationarity probe: is a level-2 macro-action a reusable component (its effect depends on the action, not on where it is applied)?

For start states h_i (encoded level-1 validation states, N of them) and macro-action latents u_j (M draws from the trained queue), the
predictor's displacement is  D_ij = P(h_i, u_j, d=2) - h_i.  Decompose its variance (over the embedding dims, summed):
  action main effect    A = Var_j( mean_i D_ij )       what the action does on average
  state main effect     S = Var_i( mean_j D_ij )       drift that every action shares at that state
  interaction           I = Var_ij( D_ij - mean_i - mean_j + mean )   the part of the effect that changes with the start state
Stationarity index = A / (A + I): 1 = the same action moves every state the same way; 0 = the effect is all context.
Also: mean pairwise cosine of D_ij across start states for the same action (1 = same direction everywhere).
Usage: HJEPA_HOME=... python diag_stationarity.py <env ant|pusht> <run> [<run> ...]"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
H = os.environ["HJEPA_HOME"]; dev = "cuda"; env = sys.argv[1]; runs = sys.argv[2:]
vc = Cache(f"{H}/l3cache/{'l1_val.pt' if env == 'ant' else 'pusht_l1_val.pt'}", dev)
g = torch.Generator(device="cpu").manual_seed(0)
starts = torch.cat([torch.arange(vc.off[e], vc.off[e] + vc.T2[e] - 3, device=dev) for e in vc.eps if vc.T2[e] > 3])
starts = starts[torch.randperm(len(starts), generator=g)[:256].to(dev)]
rep = {}
for run in runs:
    m = torch.load(f"{H}/ckpts/{env}/{run}/seed42/{run}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j2 = m.get_level(2); d_max = int(j2.seg_d_max)
    with torch.no_grad():
        emb, act = vc.span(starts, 3); N = emb.shape[0]
        h = j2.encoder.encode_info({"x": emb[:, :1]}, key="x")["embed"].view(N, -1)                         # (N, D) start states
        q = j2.get_latent_action_queue(); q = q.float().to(dev); u = q[torch.randperm(q.shape[0], generator=g)[:64].to(dev)]; M = u.shape[0]
        cond = j2.action_embed(u[None]) + j2.dur_embed(torch.full((1, M, 1), 2 / d_max, device=dev))         # (1, M, D)
        hh = h[:, None].expand(N, M, -1).reshape(N * M, 1, -1); cc = cond.expand(N, M, -1).reshape(N * M, 1, -1)
        out = j2.predict(hh, cc)[:, -1].view(N, M, -1).float()
        if getattr(j2, "factored", False):                                                                     # factored model: the predictor outputs eps; displacement = Delta(u, 2) + eps
            D = out + j2.action_effect(u[None].expand(N, M, -1), torch.full((N, M), 2, device=dev)).float()
        else:                                                                                                  # ordinary model: the predictor outputs the next state
            D = out - hh[:, 0].view(N, M, -1).float()
        mu = D.mean((0, 1)); ma = D.mean(0); ms = D.mean(1)                                                  # grand, per action (M,D), per state (N,D)
        A = ((ma - mu) ** 2).sum(-1).mean(); S = ((ms - mu) ** 2).sum(-1).mean()
        I = ((D - ma[None] - ms[:, None] + mu) ** 2).sum(-1).mean(); T = ((D - mu) ** 2).sum(-1).mean()
        Dn = torch.nn.functional.normalize(D, dim=-1); cos = torch.einsum("imd,jmd->mij", Dn, Dn)             # (M, N, N)
        off = ~torch.eye(N, dtype=torch.bool, device=dev); cos_same_action = cos[:, off].mean()
        cosu = torch.einsum("imd,ind->imn", Dn, Dn); offm = ~torch.eye(M, dtype=torch.bool, device=dev); cos_diff_action = cosu[:, offm].mean()
        disp = D.norm(dim=-1).mean(); gap = (h[:, None] - h[None]).norm(dim=-1)[off].mean()
        # action-LiDAR (Thilak et al. 2023 adapted): classes = macro-actions, samples = the displacement they produce from the N start states.
        # Sb = scatter of the per-action means, Sw = pooled within-action scatter across states; LiDAR = exp H(spectrum of Sw^-1/2 Sb Sw^-1/2).
        Dd = D.double(); mud = Dd.mean((0, 1)); mad = Dd.mean(0); Rw = (Dd - mad[None]).reshape(N * M, -1); Sw = Rw.T @ Rw / (N * M - M) + 1e-4 * torch.eye(Dd.shape[-1], device=dev, dtype=torch.float64)
        Sb = (mad - mud).T @ (mad - mud) / (M - 1); ew, V = torch.linalg.eigh(Sw); W = V @ torch.diag(ew.clamp_min(1e-12).rsqrt()) @ V.T; evl = torch.linalg.eigvalsh(W @ Sb @ W).clamp_min(0)
        def _er(ev): p_ = ev / ev.sum(); p_ = p_[p_ > 0]; return float((-(p_ * p_.log()).sum()).exp())
        lidar_action = _er(evl); Rt = (Dd - mud).reshape(N * M, -1); rankme_disp = _er(torch.linalg.eigvalsh(Rt.T @ Rt / (N * M - 1)).clamp_min(0))
    rep[run] = {"lidar_action": lidar_action, "rankme_displacement": rankme_disp, "lda_action_top8": [float(v) for v in evl.flip(0)[:8]],"N_states": N, "M_actions": M, "var_action_main": float(A), "var_state_main": float(S), "var_interaction": float(I), "var_total": float(T),
                "stationarity_index": float(A / (A + I)), "action_share_of_total": float(A / T), "cos_same_action_across_states": float(cos_same_action), "cos_different_actions_same_state": float(cos_diff_action),
                "mean_displacement_norm": float(disp), "mean_state_gap_norm": float(gap)}
    print(run, json.dumps(rep[run]), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); out = f"{H}/results/diag/stationarity_{env}.json"
prev = json.load(open(out)) if os.path.exists(out) else {}; prev.update(rep); json.dump(prev, open(out, "w"), indent=1); print("saved (merged)")
