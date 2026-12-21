import json,glob,numpy as np
H='/scratch/js16012/hjepa_home'
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else float('nan')
for env,p in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    T={}; F={}
    for f in glob.glob(f'{H}/results/diag/wptail_{env}_s*.json'): T.update(json.load(open(f)))
    for f in glob.glob(f'{H}/results/diag/wpfar_{env}_s*.json'): F.update(json.load(open(f)))
    k0=next(iter(W))
    if env=='ant':
        print('regimes',list(W[k0].keys())); print('m4 search keys',list(W[k0]['m4']['search'].keys()))
        if T: kk=next(iter(T)); print('tail keys',{a:(list(b.keys()) if isinstance(b,dict) else b) for a,b in T[kk].items()})
        kk=next(iter(F)); print('far keys',{a:(list(b.keys()) if isinstance(b,dict) else b) for a,b in F[kk].items()})
    S=['','_ts43','_ts44']
    G={'fixed':[f'{p}l2o_fixed2{s}' for s in S],'no head':[f'{p}l2o_rand_uni_nd{s}' for s in S]+[f'{p}l2o_geo0.5_nd{s}' for s in S],'head':[f'{p}l2o_rand_uni{s}' for s in S]+[f'{p}l2o_geo0.5{s}' for s in S]}
    for g,arms in G.items():
        have=[a for a in arms if a in W]
        def med(reg,key='wall_off_true'):
            v=[W[a][reg]['search'][key]['median'] for a in have if isinstance(W[a].get(reg),dict) and 'search' in W[a][reg] and key in W[a][reg]['search']]
            return f"{np.mean(v):.2f}({len(v)})" if v else '-'
        far=[(T[a]['far']['way_xy'] if (env=='ant' and a in T) else F[a]['far']['Wn']) for a in have if a in F or a in T]
        typ=[F[a]['typical']['Wn'] for a in have if a in F and 'typical' in F[a]]
        print(f"{env:9s}{g:8s} n={len(have)} success {np.nanmean([succ(env,a) for a in have]):.1f}  W m2 {med('m2')}  W m4 {med('m4')}  W plan {med('plan')}  typical {np.mean(typ) if typ else float('nan'):.2f}  far {np.mean(far) if far else float('nan'):.2f}({len(far)})")
