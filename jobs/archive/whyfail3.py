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
for label,name in [('Cube plain, no prior','cube_l2o_fixed2_fd2'),('Cube plain, prior weight 100','cube_l2o_fixed2_fd2_sp100'),('Cube plain, prior weight 1000','cube_l2o_fixed2_fd2_sp1000')]:
    E=load(name)
    if not E: print(label,'no log'); continue
    ok=[e for e in E if e['ok']]; bad=[e for e in E if not e['ok']]; u90=np.nanpercentile([e['u'] for e in ok],90); md=lambda k,L: np.nanmedian([e[k] for e in L]) if L else np.nan
    short=[e for e in bad if e['r0']>0.3]; rest=[e for e in bad if not e['r0']>0.3]; miss=[e for e in rest if e['u']>u90]; rest2=[e for e in rest if not e['u']>u90]; close=[e for e in rest2 if e['best']>0.8]; other=[e for e in rest2 if not e['best']>0.8]
    print(f"{label:30s} solved {len(ok)} failed {len(bad)} | stops short {len(short)} | misses waypoints {len(miss)} | follows waypoints, no progress {len(other)} | close {len(close)} | share of way to waypoint left, all tasks {md('u',E):.2f} | closest approach, all tasks {md('best',E):.2f}")
