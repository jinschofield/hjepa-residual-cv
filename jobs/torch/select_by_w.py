import json, glob, os, numpy as np
H = '/scratch/js16012/hjepa_home'; D = H + '/results/diag/'
g = lambda d, k: (d[k]['median'] if isinstance(d.get(k), dict) else d.get(k))
def succ(env, arm):
    v = []
    for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4*/metrics.yaml"):
        for l in open(f):
            if l.startswith('success_rate:'): v.append(float(l.split()[1]))
    return np.mean(v) if v else np.nan
for env, pre in [('ant', ''), ('fourroom', 'fourroom_'), ('pusht', 'pusht_'), ('cube', 'cube_')]:
    W = {}
    for f in glob.glob(f'{D}waypoint_{env}_*.json'): W.update(json.load(open(f)))
    A = json.load(open(f'{D}anchor_k_{env}.json')) if os.path.exists(f'{D}anchor_k_{env}.json') else {}
    rows = []
    for lab, m in [('plain', 'l2o_fixed2'), ('residual', 'l2o_fact_fixed2_resid'), ('length loss', 'l2o_rand_uni'), ('all three', 'l2o_fact_uni_resid')]:
        for ts in ['', '_ts43', '_ts44']:
            arm = pre + m + ts
            if arm not in W: continue
            w = g(W[arm]['m4']['search'], 'w1_off_path'); a = A.get(f'{env}/{arm}'); mv = (a['disp_box_median'] / a['median_true_disp']) if a else np.nan; far = (a['disp_k4_median'] / a['disp_k1_median']) if a else np.nan
            rows.append((lab + ts, w, mv, far, succ(env, arm)))
    rows = [r for r in rows if not np.isnan(r[4])]
    if not rows: print(env, 'no rows'); continue
    best = max(rows, key=lambda r: r[4]); pickW = min(rows, key=lambda r: r[1]); pickF = min([r for r in rows if not np.isnan(r[3])] or rows, key=lambda r: r[3] if not np.isnan(r[3]) else 9)
    print(f"== {env}: {len(rows)} models | best measured: {best[0]} {best[4]:.1f} | lowest W picks: {pickW[0]} {pickW[4]:.1f} | least far-action power picks: {pickF[0]} {pickF[4]:.1f}")
    for r in sorted(rows, key=lambda r: -r[4]): print(f"   {r[0]:22s} success {r[4]:5.1f} | W {r[1]:.2f} | in-range move {r[2]:.2f} | far-action growth {r[3]:.2f}")
    ws = np.array([r[1] for r in rows]); ss = np.array([r[4] for r in rows])
    if len(rows) > 3: print(f"   rank correlation of W with success over these models: {np.corrcoef(np.argsort(np.argsort(ws)), np.argsort(np.argsort(ss)))[0,1]:+.2f}")
