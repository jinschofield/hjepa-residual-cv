# Nov 30: does a fix rescue the failed tasks that showed its failure? Per task, same 50 tasks for every model.
import json,os,re,numpy as np,yaml
from scipy.stats import spearmanr, mannwhitneyu
src=open('failmode.py').read().split("names=sorted")[0]; exec(src)
ARMS={'fixed':['l2o_fixed2'],'len':['l2o_rand_uni','l2o_rand_uni_ts43','l2o_rand_uni_ts44'],'res':['l2o_fact_uni_resid','l2o_fact_uni_resid_ts43','l2o_fact_uni_resid_ts44']}
out={}
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    M={g:[np.array([[t[0],t[1],t[2],t[3]] for t in load(f'{pre}{a}_fd2')],float) for a in arms] for g,arms in ARMS.items()}
    out[env]={}
    for fix,(b,w) in [('length loss',('fixed','len')),('residual',('len','res'))]:
        after=np.mean([m[:,3] for m in M[w]],0)                      # per task: share of the with-fix seeds that solve it
        X=[];Y=[]
        for m in M[b]:
            f=m[:,3]==0; z=(m[:,:3]-np.nanmean(m[:,:3],0))/np.nanstd(m[:,:3],0); X.append(z[f]); Y.append(after[f])
        X=np.vstack(X); Y=np.concatenate(Y); row=[]
        for c,nm in enumerate(['S','u','r']):
            ok=~np.isnan(X[:,c]); rho,p=spearmanr(X[ok,c],Y[ok]) if ok.sum()>5 and np.std(Y[ok])>0 else (np.nan,np.nan)
            hi=X[ok,c]>np.median(X[ok,c]); row.append(dict(m=nm,rho=float(rho),p=float(p),n=int(ok.sum()),resc_hi=float(Y[ok][hi].mean()),resc_lo=float(Y[ok][~hi].mean())))
        out[env][fix]=row
        print(f"{env:9s} {fix:12s} failed baseline episodes {len(Y):3d}, rescued on average {Y.mean():.2f} | "+' | '.join(f"{r['m']}: rho {r['rho']:+.2f} (p {r['p']:.2f}) rescued hi {r['resc_hi']:.2f} / lo {r['resc_lo']:.2f}" for r in row))
json.dump(out,open('rescue.json','w'),indent=1)
