import json,os,re,numpy as np,yaml,importlib.util,io,contextlib
src=open('failmode.py').read().split("names=sorted")[0]; exec(src)
G=[('fixed',['l2o_fixed2']),('len',['l2o_rand_uni','l2o_rand_uni_ts43','l2o_rand_uni_ts44']),('res',['l2o_fact_uni_resid','l2o_fact_uni_resid_ts43','l2o_fact_uni_resid_ts44'])]
out={}
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    out[env]={}
    for g,arms in G:
        v=[]
        for a in arms:
            e=load(f'{pre}{a}_fd2')
            if e is None: continue
            x=np.array([[t[0],t[1],t[2],t[3]] for t in e],float)
            v.append([np.nanmedian(x[:,0]),np.nanmean(x[:,0]),np.nanmedian(x[:,1]),np.nanmean(x[:,1]),np.nanmedian(x[:,2]),np.nanmean(x[:,2]),100*x[:,3].mean()])
        m=np.mean(v,0); out[env][g]=dict(n=len(v),S_med=m[0],S_mean=m[1],u_med=m[2],u_mean=m[3],r_med=m[4],r_mean=m[5],succ=m[6],per=[[round(float(y),3) for y in r] for r in v])
        print(f"{env:9s} {g:6s} n={len(v)} S med {m[0]:5.1f} mean {m[1]:5.1f} | u med {m[2]:.2f} mean {m[3]:.2f} | r med {m[4]:.2f} mean {m[5]:.2f} | succ {m[6]:.0f}")
json.dump(out,open('fixmap.json','w'),indent=1)
