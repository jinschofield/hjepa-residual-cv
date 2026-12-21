import json,os,re,numpy as np,yaml
D='/scratch/js16012/hjepa_home/results/diag/ambition_l2'
def load(name):
    mp=f'{D}/{name}_p42_eval/metrics.yaml'
    if not os.path.exists(mp) or not os.path.exists(f'{D}/{name}_p42.jsonl'): return None
    succ=yaml.safe_load(open(mp))['episode_successes']; rows=[json.loads(l) for l in open(f'{D}/{name}_p42.jsonl')]; eps=[]; cur=None; last=None
    for q in rows:
        if q['steps_taken']==0 and q['call_idx']==0:
            cur={'left':[],'r0':(q.get('planned_final_to_goal',np.nan)/q['obs_goal_dist']) if q.get('planned_final_to_goal') is not None else np.nan,'g':[q['obs_goal_dist']],'r':[]}; eps.append(cur); last=None
        else: cur['g'].append(q['obs_goal_dist'])
        if q.get('planned_final_to_goal') is not None and q['obs_goal_dist']>0: cur['r'].append(q['planned_final_to_goal']/q['obs_goal_dist'])
        if last is not None and q.get('realised_prev_subgoal_dist') is not None and last['subgoal_from_obs']>0: cur['left'].append(q['realised_prev_subgoal_dist']/last['subgoal_from_obs']); last=None
        if q.get('subgoal_from_obs') is not None: last=q
    if len(eps)!=len(succ): return None
    out=[]
    for e,s in zip(eps,succ):
        g=np.array(e['g']); out.append(dict(ok=bool(s), r0=e['r0'], u=np.median(e['left']) if e['left'] else np.nan, best=1-g.min()/g[0], end=1-g[-1]/g[0], calls=len(g)))
    return out
print("Per task: does the length loss help where the plain model's first plan stops short, and not elsewhere?")
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    P=load(f'{pre}l2o_fixed2_fd2'); Ls=[x for x in (load(f'{pre}l2o_rand_uni{t}_fd2') for t in ['','_ts43','_ts44']) if x]; As=[x for x in (load(f'{pre}l2o_fact_uni_resid{t}_fd2') for t in ['','_ts43','_ts44']) if x]
    if not P or not Ls: print(env,'missing logs'); continue
    n=len(P); short=np.array([e['r0']>0.3 for e in P]); p=np.array([e['ok'] for e in P],float); l=np.mean([[e['ok'] for e in L] for L in Ls],0); a=np.mean([[e['ok'] for e in A] for A in As],0) if As else np.full(n,np.nan)
    lshort=np.mean([[e['r0']>0.3 for e in L] for L in Ls])
    f=lambda v,m: (100*v[m].mean() if m.any() else float('nan'))
    print(f"{env:9s} tasks {n} | first plan stops short under plain: {int(short.sum())} tasks ({100*short.mean():.0f}%), under the length loss: {100*lshort:.0f}%")
    print(f"          tasks WITH the problem:    plain {f(p,short):5.1f} -> length loss {f(l,short):5.1f} (gain {f(l,short)-f(p,short):+5.1f}) -> all three {f(a,short):5.1f}")
    print(f"          tasks WITHOUT the problem: plain {f(p,~short):5.1f} -> length loss {f(l,~short):5.1f} (gain {f(l,~short)-f(p,~short):+5.1f}) -> all three {f(a,~short):5.1f}")
