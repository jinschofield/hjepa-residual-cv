import json,os,numpy as np,yaml
D='/scratch/js16012/hjepa_home/results/diag/ambition_l2'
def load(name):
    mp=f'{D}/{name}_p42_eval/metrics.yaml'
    if not os.path.exists(mp) or not os.path.exists(f'{D}/{name}_p42.jsonl'): return None
    succ=yaml.safe_load(open(mp))['episode_successes']; rows=[json.loads(l) for l in open(f'{D}/{name}_p42.jsonl')]; eps=[]; cur=None
    for q in rows:
        if q['steps_taken']==0 and q['call_idx']==0: cur=[]; eps.append(cur)
        cur.append(q)
    if len(eps)!=len(succ): return None
    out=[]
    for calls,s in zip(eps,succ):
        g=np.sqrt([c['obs_goal_dist'] for c in calls]); prom=[]; size=[]; left=[]; real=[]; r=[]
        for i,c in enumerate(calls):
            if c.get('subgoal_to_goal') is not None and c['obs_goal_dist']>0:
                prom.append(1-np.sqrt(c['subgoal_to_goal'])/np.sqrt(c['obs_goal_dist'])); size.append(np.sqrt(c['subgoal_from_obs'])/np.sqrt(c['obs_goal_dist']))
                if i+1<len(calls):
                    n=calls[i+1]; real.append(1-np.sqrt(n['obs_goal_dist'])/np.sqrt(c['obs_goal_dist']))
                    if n.get('realised_prev_subgoal_dist') is not None and c['subgoal_from_obs']>0: left.append(np.sqrt(n['realised_prev_subgoal_dist'])/np.sqrt(c['subgoal_from_obs']))
            if c.get('planned_final_to_goal') is not None and c['obs_goal_dist']>0: r.append(np.sqrt(c['planned_final_to_goal'])/np.sqrt(c['obs_goal_dist']))
        m=lambda v: float(np.median(v)) if len(v) else np.nan
        out.append(dict(ok=bool(s), promised=m(prom), size=m(size), left=m(left), realised=m(real), plan_left=m(r), r0=r[0] if r else np.nan, best=1-g.min()/g[0], sizes=size, lefts=left))
    return out
for env,pre in [('ant',''),('pusht','pusht_'),('cube','cube_')]:
    E=[]
    for a in ['l2o_fact_uni_resid','l2o_fact_uni_resid_ts43','l2o_fact_uni_resid_ts44']:
        x=load(f'{pre}{a}_fd2'); E+= x or []
    ok=[e for e in E if e['ok']]; bad=[e for e in E if not e['ok']]; md=lambda k,L: np.nanmedian([e[k] for e in L])
    print(f"== {env}, all three: {len(ok)} solved, {len(bad)} failed   (distances, not squared; medians over each task's planning calls, then over tasks)")
    for k,lab in [('size','first waypoint: its distance from the agent / distance to the goal'),('promised','progress the first waypoint promises (share of goal distance)'),('left','share of the way to the waypoint left when the agent next plans'),('realised','progress really made per planning call'),('plan_left','goal distance left at the END of the imagined plan'),('best','closest approach to the goal over the episode')]:
        print(f"   {lab:72s} solved {md(k,ok):+.2f}   failed {md(k,bad):+.2f}")
    # within failed tasks: is the waypoint missed more when it is larger?
    s=np.concatenate([np.array(e['sizes'][:len(e['lefts'])]) for e in bad if e['lefts']]); l=np.concatenate([np.array(e['lefts']) for e in bad if e['lefts']])
    if len(s)>20:
        q=np.quantile(s,[1/3,2/3]); print(f"   failed tasks, per call: share left for small / medium / large waypoints: {np.median(l[s<=q[0]]):.2f} / {np.median(l[(s>q[0])&(s<=q[1])]):.2f} / {np.median(l[s>q[1]]):.2f}   (corr of size and share left {np.corrcoef(s,l)[0,1]:+.2f}, n {len(s)})")
