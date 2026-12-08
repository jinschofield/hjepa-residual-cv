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
for env,pre in [('cube','cube_'),('pusht','pusht_'),('ant','')]:
    for label,arms in [('plain',['l2o_fixed2']),('length loss',['l2o_rand_uni','l2o_rand_uni_ts43','l2o_rand_uni_ts44']),('length loss + residual',['l2o_fact_uni_resid','l2o_fact_uni_resid_ts43','l2o_fact_uni_resid_ts44'])]:
        E=[]
        for a in arms: E+= load(f'{pre}{a}_fd2') or []
        if not E: print(env,label,'no log'); continue
        ok=[e for e in E if e['ok']]; bad=[e for e in E if not e['ok']]; u90=np.nanpercentile([e['u'] for e in ok],90); n=len(E)
        short=[e for e in bad if e['r0']>0.3]; rest=[e for e in bad if not e['r0']>0.3]; miss=[e for e in rest if e['u']>u90]; rest2=[e for e in rest if not e['u']>u90]; other=[e for e in rest2 if not e['best']>0.8]
        print(f"{env:6s} {label:24s} runs {n:3d} | solved {100*len(ok)/n:4.0f}% | stops short {100*len(short)/n:4.0f}% | misses waypoints {100*len(miss)/n:4.0f}% | follows waypoints, no progress {100*len(other)/n:4.0f}%")
