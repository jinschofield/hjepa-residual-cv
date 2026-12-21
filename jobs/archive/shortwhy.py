import json,glob,numpy as np
H='/scratch/js16012/hjepa_home/results/diag'
g=lambda d,k: (d[k]['median'] if isinstance(d.get(k),dict) else d.get(k))
for env,pre in [('pusht','pusht_'),('ant',''),('cube','cube_'),('fourroom','fourroom_')]:
    W={}
    for f in glob.glob(f'{H}/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    k0=next(iter(W)); print(f"== {env}: plan regime K={W[k0]['plan']['K']} actions, goal {W[k0]['plan']['D']} segments ahead")
    for lab,arm in [('plain','l2o_fixed2'),('length loss','l2o_rand_uni'),('all three','l2o_fact_uni_resid')]:
        rows=[W[a] for a in [pre+arm,pre+arm+'_ts43',pre+arm+'_ts44'] if a in W]
        if not rows: print('  ',lab,'missing'); continue
        def m(reg,who,k):
            v=[g(r[reg][who],k) for r in rows if k in r[reg][who] and g(r[reg][who],k) is not None]; return np.mean(v) if v else float('nan')
        print(f"   {lab:12s} n={len(rows)} | distance left at the end / start distance: search {m('plan','search','cost'):.2f}, real actions {m('plan','real','cost'):.2f}   [4 steps: search {m('m4','search','cost'):.2f}, real {m('m4','real','cost'):.2f}] | first waypoint size: search {m('plan','search','w1_size'):.2f}, real {m('plan','real','w1_size'):.2f} | first-waypoint progress: search {m('plan','search','w1_progress'):+.2f}, real {m('plan','real','w1_progress'):+.2f}")
