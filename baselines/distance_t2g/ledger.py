"""Dec 11: compute ledger, one row per (method, environment, task set): planning FLOPs per episode, extra parameters, training GPU-hours.
CPU; loads the model object (and head) only to count FLOPs, so run it inside a job, not on a login node.

  python ledger.py --model <planner twin obj> --run <results dir with p42 p43 p44> [--head <head.pt>] --method <name> --out <json>

Planning FLOPs per episode (analytic, from the planner's own records, planning_compute.json of each planner seed):
  level L solve record r: sum(n_iters) x num_samples x [horizon x F_pred(L) + F_score(L)] x 3   (gradient search: forward + backward ~ 3x forward)
  F_pred(2): one level-2 predictor call, batch 1 (torch FlopCounterMode, as h_jepa/diag_flops.py); F_pred(1): one level-1 predictor call.
  F_score(2) with a head: 3 x F_head (plan end, forward + backward) + F_head (start, no grad), per candidate per iteration; 0 without.
  The latent squared distance (3 D FLOPs) is ignored.  Divided by the number of episodes (len of the planner's tasks, metrics num_episodes).
Measured check: planner wall-clock per episode (sum of wall_clock in the same records).
Training: head train_seconds (head.pt.json) x 1 GPU / packing factor; the length loss: train time of l2o_rand_uni minus l2o_fixed2 from epoch
checkpoint times (--train_dirs), both on Torch; extra params: head params_used_by_planner, length loss: dur_head parameters."""
import argparse, glob, json, os, sys
import numpy as np, torch
HJ = os.environ.get("HJEPA_CODE", "/scratch/js16012/H-JEPA_official/h_jepa"); sys.path.insert(0, HJ); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from torch.utils.flop_counter import FlopCounterMode


def flops(fn):
    with FlopCounterMode(display=False) as fc: fn()
    return int(fc.get_total_flops())


@torch.no_grad()
def pred_flops(model):
    """Per-call FLOPs of each level's predictor, batch 1, one step.  None where the call signature does not fit (then only wall-clock)."""
    out = {}
    for L in (1, 2):
        try:
            j = model.get_level(L); D = int(j.predictor.__dict__.get("input_dim", 0)) or None
            q = j.get_latent_action_queue() if L == 2 else None; La = int(q.shape[-1]) if q is not None and q.numel() else 4
            Dh = next(m.out_features for m in reversed(list(j.encoder.modules())) if isinstance(m, torch.nn.Linear)) if D is None else D
            h = torch.randn(1, 1, Dh)
            if L == 2:
                d_max = int(getattr(j, "seg_d_max", 2)); c = j.action_embed(torch.randn(1, 1, La)).float() + j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
            else:
                c = torch.randn(1, 1, int(j.action_embed(torch.randn(1, 1, j.action_embed[0].in_features if hasattr(j.action_embed, "__getitem__") else 2)).shape[-1]))
            out[L] = flops(lambda: j.predict(h, c))
        except Exception as ex:
            out[L] = None; print(f"level {L} predictor FLOPs not counted: {repr(ex)[:160]}", flush=True)
    return out


def head_flops(path):
    import heads as HD
    h, ck = HD.load_head(path); D = int(ck["din"]); s, g = torch.randn(1, D), torch.randn(1, D)
    return flops(lambda: h.distance(s, g)), int(ck.get("params_used_by_planner", sum(p.numel() for p in h.parameters()))), ck


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--run", required=True); ap.add_argument("--head", default=None)
    ap.add_argument("--method", required=True); ap.add_argument("--out", required=True); ap.add_argument("--pack", type=float, default=3.0, help="processes per GPU in the head-training job")
    ap.add_argument("--train_dirs", nargs=2, default=None, metavar=("PLAIN_DIR", "LL_DIR"), help="ckpt dirs (seed42) of l2o_fixed2 and l2o_rand_uni for the length-loss training delta")
    a = ap.parse_args(); torch.set_grad_enabled(False)
    m = torch.load(a.model, map_location="cpu", weights_only=False).eval(); F_pred = pred_flops(m)
    F_head, P_head, ck = head_flops(a.head) if a.head else (0, 0, None)
    row = {"method": a.method, "run": a.run, "model": a.model, "head": a.head, "F_pred": F_pred, "F_head_fwd": F_head, "extra_params": P_head, "per_seed": {}}
    for f in sorted(glob.glob(os.path.join(a.run, "p*", "planning_compute.json"))):
        seed = os.path.basename(os.path.dirname(f)); recs = json.load(open(f)); n_ep = None
        my = os.path.join(os.path.dirname(f), "metrics.yaml")
        if os.path.exists(my):
            for line in open(my):
                if line.startswith("num_episodes:"): n_ep = int(line.split()[1])
        n_ep = n_ep or 50
        fl = {1: 0.0, 2: 0.0}; hf = {1: 0.0, 2: 0.0}; wall = 0.0; it = {1: 0, 2: 0}
        for r in recs:
            L = int(r["level"]); n = int(sum(r["n_iters"])); S = int(r.get("num_samples", 1)); hz = int(r.get("horizon", r.get("planning_horizon", 1)))
            score = (3 * F_head + F_head) if (L == 2 and a.head) else 0
            if F_pred.get(L) is not None: fl[L] += n * S * (hz * F_pred[L] * 3 + score)
            hf[L] += n * S * score
            it[L] += n; w = r.get("wall_clock", 0); wall += float(np.sum(w)) if isinstance(w, list) else float(w)
        row["per_seed"][seed] = {"episodes": n_ep, "flops_per_episode_l2": fl[2] / n_ep, "flops_per_episode_l1": fl[1] / n_ep,
                                 "flops_per_episode": (fl[1] + fl[2]) / n_ep, "head_flops_per_episode": hf[2] / n_ep,
                                 "level2_iters_per_episode": it[2] / n_ep, "level1_iters_per_episode": it[1] / n_ep, "planner_wall_s_per_episode": wall / n_ep}
    ps = row["per_seed"].values()
    if ps:
        row["mean_flops_per_episode"] = float(np.mean([p["flops_per_episode"] for p in ps])); row["mean_wall_s_per_episode"] = float(np.mean([p["planner_wall_s_per_episode"] for p in ps]))
    if ck is not None:
        row["head_train_gpu_h"] = float(ck["train_seconds"]) / 3600.0 / a.pack; row["head_train_seconds_wall"] = float(ck["train_seconds"]); row["head_steps"] = int(ck["steps_done"])
    if a.train_dirs:
        def train_s(d):
            ts = sorted(os.path.getmtime(p) for p in glob.glob(os.path.join(d, "*_epoch_*_object.ckpt"))); c = os.path.join(d, "config.yaml")
            return (ts[-1] - os.path.getmtime(c)) if ts and os.path.exists(c) else None
        tp, tl = train_s(a.train_dirs[0]), train_s(a.train_dirs[1]); row["train_s_plain"], row["train_s_lenloss"] = tp, tl
        row["lenloss_extra_train_gpu_h"] = (tl - tp) / 3600.0 if tp and tl else None
        try:
            ll = torch.load(glob.glob(os.path.join(a.train_dirs[1], "*_object.ckpt"))[0], map_location="cpu", weights_only=False).get_level(2)
            row["lenloss_extra_params"] = int(sum(p.numel() for p in ll.dur_head.parameters()))
        except Exception as ex: row["lenloss_extra_params"] = None; print("dur_head params not counted:", repr(ex)[:160])
    json.dump(row, open(a.out, "w"), indent=1); print("LEDGER " + json.dumps({k: v for k, v in row.items() if k != "per_seed"}), flush=True)


if __name__ == "__main__":
    main()
