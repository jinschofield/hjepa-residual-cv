"""Dec 9: across models within each environment, rank correlation with success of (1) the extra move of a 4x latent action
(anchor_k disp_k4/disp_k1, as deck_corr_dec6.py) and (2) the forward share after one step (why_<env>_corr.json, B t=0.25 keep1).
Success as deck_corr_dec6.py. Writes fws_corr_dec9.json with every point for the slide."""
import glob, json, re
import numpy as np
R = "/scratch/js16012/hjepa_home/results"
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
CFG = {"ant": "ant_l2_seg", "fourroom": "fourroom_l2_seg", "pusht": "pusht_l2_seg", "cube": "cube_l2_seg", "scene": "cpu"}
def succ(model, cfg):
    v = []
    for m in glob.glob("%s/%s_fd2/%s/p*/metrics.yaml" % (R, model, cfg)):
        x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
        if x: v.append(float(x.group(1)))
    return float(np.mean(v)) if v else None
def rank(x): x = np.asarray(x, float); r = np.empty(len(x)); r[x.argsort(kind="mergesort")] = np.arange(len(x)); return r
def rho(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1])
def boot(a, b, n=2000):
    a, b = np.asarray(a), np.asarray(b); g = np.random.default_rng(0); v = []
    for _ in range(n):
        i = g.integers(0, len(a), len(a)); v.append(rho(a[i], b[i]))
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
out = {}
for env in PRE:
    K = json.load(open("%s/diag/anchor_k_%s.json" % (R, env)))
    try: W = json.load(open("%s/diag/why_%s_corr.json" % (R, env)))
    except Exception: W = {}
    pts = []
    for k, v in K.items():
        m = k.split("/")[-1]; s = succ(m, CFG[env])
        if s is None: continue
        em = v["disp_k4_median"] / v["disp_k1_median"] if v.get("disp_k1_median") else None
        fs = W.get(m, {}).get("B", {}).get("0.25", {}).get("keep1")
        pts.append({"m": m, "succ": s, "extra": em, "fwd": fs, "resid": "resid" in m, "fact": bool(W.get(m, {}).get("factored", v.get("factored"))), "mode": W.get(m, {}).get("mode")})
    res = {"pts": pts}
    for nm in ("extra", "fwd"):
        q = [p for p in pts if p[nm] is not None]
        if len(q) > 4:
            a, b = [p[nm] for p in q], [p["succ"] for p in q]
            res[nm] = {"n": len(q), "rho": rho(a, b), "ci": boot(a, b)}
            print("%-9s %-5s n=%3d rho %+.2f  95%% boot [%+.2f, %+.2f]" % (env, nm, len(q), res[nm]["rho"], *res[nm]["ci"]))
        else: print("%-9s %-5s too few (%d)" % (env, nm, len(q)))
    out[env] = res
json.dump(out, open("/scratch/js16012/tmp/bypass/fws_corr_dec9.json", "w"), indent=1)
