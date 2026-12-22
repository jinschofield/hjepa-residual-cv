"""Dec 22: Adversarial World Modeling (AWM) as a fine-tune of a top level.
Agrawal et al. 2025, "Closing the Train-Test Gap in World Models for Gradient-Based Planning", arXiv 2512.09929, Eq. 6 and Algorithm 3.

    min_theta  E [ max_{|dz|_inf <= eps_z, |da|_inf <= eps_a}  || f_theta(z_t + dz, a_t + da) - z_{t+1} ||^2 ]

The inner maximum is approximated as in the paper: a uniform start in the box, then one signed-gradient ascent step of size
1.25 * eps, clipped back to the box (FGSM with a random start).  The radii are eps = lambda * std, with the std of Algorithm 3
(for each window of the minibatch the standard deviation over its entries, then the mean over the windows), fixed from the
first minibatch.

Here z_t is the top-level state that the predictor reads (the output of the level's encoder at a segment boundary) and a_t is
the latent macro-action (the output of the action encoder, which is the variable that the level-2 planner searches).  The
perturbed macro-action passes through the unchanged conditioning map (action_embed, plus the duration embedding).  The target
z_{t+1} is the unperturbed next state.  Only the prediction term is replaced; every other loss term of train_l3 stays as it is.

Switched on by train_l3.py --awm_z LAMBDA_Z --awm_a LAMBDA_A (both 0 = off, which leaves train_l3 unchanged).
"""
import json, os
import torch
from torch.nn import functional as F


def _radii(h, latent, a):
    """eps_z, eps_a from the first minibatch (Algorithm 3: mean over windows j of std({x^j_1, ..., x^j_T})).
    With AWM_EPS_FILE set, the radii are written there once and read back after a requeue, so a resumed run keeps the same radii."""
    f = os.environ.get("AWM_EPS_FILE")
    if f and os.path.exists(f):
        d = json.load(open(f)); print(f"AWM: radii read back from {f}: eps_z {d['eps_z']:.6f} eps_a {d['eps_a']:.6f} (lambda_z {d['lambda_z']} lambda_a {d['lambda_a']})", flush=True)
        assert abs(d["lambda_z"] - float(a.awm_z)) < 1e-12 and abs(d["lambda_a"] - float(a.awm_a)) < 1e-12, "AWM_EPS_FILE was written with other scales"
        return float(d["eps_z"]), float(d["eps_a"])
    with torch.no_grad():
        sz = float(h.detach().float().flatten(1).std(dim=1).mean()); sa = float(latent.detach().float().flatten(1).std(dim=1).mean())
    ez, ea = float(a.awm_z) * sz, float(a.awm_a) * sa
    print(f"AWM: lambda_z {a.awm_z} lambda_a {a.awm_a} | std of the first minibatch: state {sz:.5f} action {sa:.5f} | fixed radii eps_z {ez:.6f} eps_a {ea:.6f} "
          f"| state window {tuple(h.shape)} action window {tuple(latent.shape)}", flush=True)
    if f: json.dump({"lambda_z": float(a.awm_z), "lambda_a": float(a.awm_a), "std_z": sz, "std_a": sa, "eps_z": ez, "eps_a": ea, "state_window": list(h.shape), "action_window": list(latent.shape)}, open(f, "w"))
    return ez, ea


def adversarial_pred_loss(jepa3, h, latent, seg_len, a, history, mode="none"):
    """h (B, n+1, D) top-level states, latent (B, n, L) latent macro-actions, seg_len (B, n).  Returns the prediction loss on the
    adversarially perturbed inputs (a scalar with gradient into the model) and a dict of values for the log."""
    assert mode == "none" and not getattr(jepa3, "factored", False), "AWM is implemented for the plain predictor only"
    if getattr(a, "_awm_eps", None) is None: a._awm_eps = _radii(h, latent, a)
    ez, ea = a._awm_eps
    hin, lat, target = h[:, :history], latent[:, :history], h[:, 1 : history + 1]
    dur = jepa3.dur_embed((seg_len[:, :history].to(lat.dtype) / a.d_max)[..., None])

    # inner step: the inputs are constants, only the perturbations carry a gradient (no gradient reaches the parameters here)
    hd, ld, td, dd = hin.detach(), lat.detach(), target.detach(), dur.detach()
    dz = ((torch.rand_like(hd, dtype=torch.float32) * 2 - 1) * ez).requires_grad_(True)
    da = ((torch.rand_like(ld, dtype=torch.float32) * 2 - 1) * ea).requires_grad_(True)
    p = jepa3.predict(hd.float() + dz, jepa3.action_embed(ld.float() + da) + dd)
    err = ((p.float() - td.float()) ** 2).sum(-1).mean()
    gz, ga = torch.autograd.grad(err, [dz, da])
    with torch.no_grad():
        dz = (dz + 1.25 * ez * gz.sign()).clamp(-ez, ez); da = (da + 1.25 * ea * ga.sign()).clamp(-ea, ea)

    # outer step: train the prediction on the perturbed inputs against the unchanged target
    pred_adv = jepa3.predict(hin.float() + dz, jepa3.action_embed(lat.float() + da) + dur)
    loss = F.mse_loss(pred_adv, target)
    with torch.no_grad():
        info = {"awm_dz": dz.abs().mean(), "awm_da": da.abs().mean(), "awm_inner": err.detach() / hin.shape[-1]}
    return loss, info
