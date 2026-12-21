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
H='/scratch/js16012/hjepa_home/results'
def per_task(arm, env):
    p=f'{H}/{arm}_fd2/{env}_l2_seg/p42/metrics.yaml'
    if not os.path.exists(p): return None
    d=yaml.safe_load(open(p)); v=d.get('episode_successes'); return np.array(v,float) if v is not None and len(v)==50 else None
print("Tasks are flagged by the PLAIN model (training seed 42): its first plan leaves more than 30% of the way. Success on flagged / unflagged tasks, planner seed 42.")
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    P=load(f'{pre}l2o_fixed2_fd2')
    if not P: print(env,'no plain log'); continue
    short=np.array([e['r0']>0.3 for e in P]); print(f"== {env}: flagged {int(short.sum())} of {len(P)} tasks")
    for lab,m in [('plain, same seed (defines the flag)','l2o_fixed2'),('plain, other seeds (control for chance)','l2o_fixed2@'),('residual only (does not target reach)','l2o_fact_fixed2_resid*'),('length loss only','l2o_rand_uni*'),('all three','l2o_fact_uni_resid*')]:
        tags=[''] if not m.endswith(('*','@')) else (['_ts43','_ts44'] if m.endswith('@') else ['','_ts43','_ts44']); mm=m.rstrip('*@')
        V=[x for x in (per_task(pre+mm+t, env) for t in tags) if x is not None]
        if not V: print(f"   {lab:40s} no per-task results"); continue
        v=np.mean(V,0); a=100*v[short].mean() if short.any() else float('nan'); b=100*v[~short].mean() if (~short).any() else float('nan')
        print(f"   {lab:40s} n={len(V)} | flagged {a:5.1f} | unflagged {b:5.1f} | all {100*v.mean():5.1f}")
