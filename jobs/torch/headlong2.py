import json,glob,numpy as np
H='/scratch/js16012/hjepa_home'; T={}
for f in glob.glob(f'{H}/results/diag/wptail_ant_s*.json'): T.update(json.load(open(f)))
S=['','_ts43','_ts44']; G={'fixed':[f'l2o_fixed2{s}' for s in S],'no head':[f'l2o_rand_uni_nd{s}' for s in S]+[f'l2o_geo0.5_nd{s}' for s in S],'head':[f'l2o_rand_uni{s}' for s in S]+[f'l2o_geo0.5{s}' for s in S]}
k0=next(iter(T)); print({k:(v if not isinstance(v,dict) else v) for k,v in T[k0]['far'].items()})
for g,arms in G.items():
    have=[a for a in arms if a in T]
    for sub in ['typical','far']:
        def m(k):
            v=[T[a][sub][k] for a in have]; v=[x['median'] if isinstance(x,dict) and 'median' in x else x for x in v]
            return np.round(v,2).tolist() if not isinstance(v[0],dict) else 'dict'
        print(g,sub,len(have),'k4_reach_xy',m('k4_reach_xy'),'k9_reach_xy',m('k9_reach_xy'),'way_xy',m('way_xy'),'k9_closest_xy',m('k9_closest_xy'))
