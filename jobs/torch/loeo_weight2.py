# Nov 27, user's rule, fixed before running: the more the state change depends on the action alone as opposed to the state alone, the less weight on empowerment.
#   attribute A = action-only share / (action-only share + state-only share), fixed-stride model.  Also reported: action-only share (yesterday's), and action-only / state-only.
#   (1) leave one environment out, as before.  (2) per-model version: A measured on each model; pooled regression of z(success) on z(E), z(O), z(E) x A, clustered by environment.
import json,glob,os,re,numpy as np
exec(open("weight_r2.py").read().split("z=lambda")[0])
z=lambda v:(np.asarray(v,float)-np.mean(v))/(np.std(v) or 1); r=lambda x,y: float(np.corrcoef(x,y)[0,1])
I="/scratch/js16012/tmp/info"; B=json.load(open("/scratch/js16012/hjepa_home/results/diag/bypass.json")); D={}
att={"action/(action+state)":lambda b:b["var_share_action_only"]/(b["var_share_action_only"]+b["var_share_state_only"]),"action-only share":lambda b:b["var_share_action_only"],"action/state":lambda b:b["var_share_action_only"]/b["var_share_state_only"],"(action+interaction) share":lambda b:1-b["var_share_state_only"]}
for env,name in (("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube")):
    S=[];E=[];O=[];M=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; q=json.load(open(f)); a=A.get(f"{env}/{arm}"); s=succ.get((env,arm))
        if s is None or s<15 or a is None or "mi_inv_pred" not in q: continue
        S.append(s);E.append(q["mi_inv_pred"]);O.append(a["disp_x4_median"]);M.append(B.get(f"{env}/{arm}"))
    zS,zE,zO=z(S),z(E),z(O); b,*_=np.linalg.lstsq(np.column_stack([zE,zO]),zS,rcond=None)
    D[name]=dict(zS=zS,zE=zE,zO=zO,b=b,M=M,fx=B[f"{env}/{'' if env=='ant' else env+'_'}l2o_fixed2"])
for an,fn in att.items():
    out=[]
    for h in D:
        tr=[n for n in D if n!=h]; a=np.array([fn(D[n]["fx"]) for n in tr]); g,al=np.polyfit(a,np.array([D[n]["b"][0] for n in tr]),1); bO=np.mean([D[n]["b"][1] for n in tr])
        d=D[h]; pe=al+g*fn(d["fx"]); x=r(pe*d["zE"]+bO*d["zO"],d["zS"]); out.append((h,fn(d["fx"]),pe,d["b"][0],x))
    print(f"[{an}] "+" | ".join(f"{h}: A {a:.3f}, predicted wE {pe:+.2f} (own {own:+.2f}), r {x:+.2f} R2 {x*x:.2f}{'' if x>0 else ' WRONG SIGN'}" for h,a,pe,own,x in out)+f" | mean R2 {np.mean([x*x if x>0 else -x*x for *_,x in out]):.2f}")
print("per-model version")
for an,fn in list(att.items())[:2]:
    rows=[(n,d["zS"][i],d["zE"][i],d["zO"][i],fn(m)) for n,d in D.items() for i,m in enumerate(d["M"]) if m]
    env=np.array([q[0] for q in rows]); zS,zE,zO,Am=[np.array([q[k] for q in rows],float) for k in (1,2,3,4)]
    X=np.column_stack([zE,zO,zE*(Am-Am.mean())]); b,*_=np.linalg.lstsq(X,zS,rcond=None); res=zS-X@b
    X2=np.column_stack([zE,zO]); b2,*_=np.linalg.lstsq(X2,zS,rcond=None)
    # cluster bootstrap over models within environment
    rng=np.random.default_rng(0); bs=[]
    for _ in range(2000):
        idx=np.concatenate([rng.choice(np.where(env==e)[0],size=(env==e).sum()) for e in D]); bb,*_=np.linalg.lstsq(X[idx],zS[idx],rcond=None); bs.append(bb[2])
    lo,hi=np.percentile(bs,[2.5,97.5])
    print(f"[{an}] models {len(rows)} ({', '.join(f'{e} {int((env==e).sum())}' for e in D)}) | interaction weight {b[2]:+.2f} per unit A (95% bootstrap {lo:+.2f} to {hi:+.2f}); A sd {Am.std():.3f}, so {b[2]*Am.std():+.2f} per sd of A | R2 {1-res.var()/zS.var():.3f} vs {1-(zS-X2@b2).var()/zS.var():.3f} without | within-environment only: "+", ".join(f"{e} {np.linalg.lstsq(np.column_stack([zE,zO,zE*(Am-Am[env==e].mean())])[env==e],zS[env==e],rcond=None)[0][2]:+.1f}" for e in D))
