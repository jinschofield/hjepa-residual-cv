"""Dec 9 hijack test. Runs run_demo.py (normal AntMaze evaluation + read-only step log and waypoint log) with one more read-only hook
on the top-level (level-2) gradient solve. Per planning call it records:
  chosen z sequence (T, A); its step-wise nearest real z in the stored set (queue) and the distances;
  the planner's own imagined cost (get_cost) of: [chosen, snapped, K sequences of real z drawn from the queue];
  the imagined level-2 states of the chosen and the snapped sequence.
Once per process: the queue, and the real-vs-real nearest-neighbour distances (2048 queue codes vs the rest).
Uses its own torch.Generator, so the global RNG (and so the run) is untouched.
Usage: HIJACK_OUT=<file.pt> hijack_run.py <steplog.pt> <hydra overrides...>"""
import os, sys, atexit, runpy
import torch
HJ = "/scratch/js16012/H-JEPA_official/h_jepa"
sys.path.insert(0, HJ); sys.path.insert(0, os.path.dirname(HJ))
import stable_worldmodel.solver.gd as GD

OUT = os.environ["HIJACK_OUT"]; K = int(os.environ.get("HIJACK_K", 64))
REC = {"plans": [], "ref": None}
_orig = GD.GradientSolver.solve


def _save():
    os.makedirs(os.path.dirname(OUT), exist_ok=True); torch.save(REC, OUT)


atexit.register(_save)


def _solve(self, info_dict, *a, **k):
    out = _orig(self, info_dict, *a, **k)
    if int(getattr(self, "level", 1)) != 2: return out
    try:
        with torch.no_grad():
            A = out["actions"].detach().float()                                   # (B, T, Ad)
            q = self.model.get_latent_action_queue().detach().float().cpu().reshape(-1, A.shape[-1])
            if REC["ref"] is None:
                g = torch.Generator().manual_seed(0); idx = torch.randperm(q.shape[0], generator=g)[:2048]
                rr = []
                for c in range(0, len(idx), 64):                                   # chunked: the stored set can be large
                    ii = idx[c:c + 64]; d = torch.cdist(q[ii], q); d[torch.arange(len(ii)), ii] = float("inf"); rr.append(d.min(1).values)
                qs = q if q.shape[0] <= 2_000_000 else q[torch.randperm(q.shape[0], generator=g)[:2_000_000]]
                REC["ref"] = {"queue": q.clone() if q.shape[0] <= 200_000 else qs[:200_000].clone(), "rr_nn": torch.cat(rr), "n": int(q.shape[0]),
                              "box": (torch.quantile(qs, 0.02, dim=0), torch.quantile(qs, 0.98, dim=0))}
                print(f"hijack: queue {tuple(q.shape)} rr_nn median {float(REC['ref']['rr_nn'].median()):.4f}", flush=True)
            B, T, Ad = A.shape; Ac = A.cpu()
            dd = torch.cdist(Ac.reshape(-1, Ad), q); nnd, nni = dd.min(1)
            snapped = q[nni].reshape(B, T, Ad)
            g = torch.Generator().manual_seed(1000 + len(REC["plans"]))
            rnd = q[torch.randint(q.shape[0], (B, K, T), generator=g)]            # (B, K, T, Ad)
            cands = torch.cat([Ac[:, None], snapped[:, None], rnd], 1).to(A.device)   # (B, 2 + K, T, Ad)
            S = cands.shape[1]
            info = self._expand_info_dict_for_samples(info_dict, 0, self.n_envs, num_samples=S)
            info["cost_last_n"] = max(1, int(self._config.cost_last_n)); info["intermediate_cost_weight"] = float(self._config.intermediate_cost_weight)
            costs = self.model.get_cost(dict(info), cands).detach().float().cpu()     # (B, S)
            info2 = self._expand_info_dict_for_samples(info_dict, 0, self.n_envs, num_samples=2)
            ro = self.model.rollout(info2, cands[:, :2])
            pe = ro["predicted_embed_0"].detach().float().cpu()                      # (B, 2, ctx + T, D)
            REC["plans"].append({"chosen": Ac[0].clone(), "snapped": snapped[0].clone(), "nn_dist": nnd.reshape(B, T)[0].clone(),
                                 "cost_chosen": float(costs[0, 0]), "cost_snapped": float(costs[0, 1]), "cost_rand": costs[0, 2:].clone(),
                                 "best_cost": float(out["best_cost"][0]) if "best_cost" in out else None,
                                 "pred_chosen": pe[0, 0].clone(), "pred_snapped": pe[0, 1].clone(), "T": T})
            if len(REC["plans"]) <= 2 or len(REC["plans"]) % 10 == 0:
                p = REC["plans"][-1]
                print(f"hijack plan {len(REC['plans'])}: T {T} nn/rr {float(p['nn_dist'].median() / REC['ref']['rr_nn'].median()):.2f} cost chosen {p['cost_chosen']:.4f} snapped {p['cost_snapped']:.4f} rand min {float(p['cost_rand'].min()):.4f} best_cost {p['best_cost']}", flush=True)
                _save()
    except Exception as e:
        print(f"hijack error: {e!r}", flush=True)
    return out


GD.GradientSolver.solve = _solve
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "hjepa_vision_demo", "run_demo.py")] + sys.argv[1:]
runpy.run_path("/scratch/js16012/hjepa_vision_demo/run_demo.py", run_name="__main__")
