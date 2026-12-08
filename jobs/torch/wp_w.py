import json,glob,numpy as np
H='/scratch/js16012/hjepa_home/results/diag'
g=lambda d,k: (d[k]['median'] if isinstance(d.get(k),dict) else d.get(k))
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    W={}
    for f in glob.glob(f'{H}/waypoint_{env}_*.json'): W.update(json.load(open(f)))
    ks=[k for k in W if 'wp' in k or k==pre+'l2o_fixed2']
    for k in sorted(ks):
        s=W[k]['m4']['search']; print(env,k,'| keys',[x for x in s.keys()][:8] if k==sorted(ks)[0] else '', '| W(4 steps)',{x:round(g(s,x),3) for x in s if 'way' in x or x=='cost'})
