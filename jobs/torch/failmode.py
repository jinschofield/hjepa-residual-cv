import json,glob,os,re,numpy as np,yaml
from scipy.stats import mannwhitneyu
D='/scratch/js16012/hjepa_home/results/diag/ambition_l2'
def load(name):
    mp=f'{D}/{name}_p42_eval/metrics.yaml'
    if not os.path.exists(mp): return None
    succ=yaml.safe_load(open(mp))['episode_successes']; rows=[json.loads(l) for l in open(f'{D}/{name}_p42.jsonl')]
    eps=[]; cur=None; last=None
    for q in rows:
        if q['steps_taken']==0 and q['call_idx']==0:
            cur={'S':[],'sat':[],'left':[],'reach0':q.get('planned_final_to_goal',np.nan)/q['obs_goal_dist'] if q.get('planned_final_to_goal') is not None else np.nan}; eps.append(cur); last=None
        if last is not None and q.get('realised_prev_subgoal_dist') is not None and last['subgoal_from_obs']>0: cur['left'].append(q['realised_prev_subgoal_dist']/last['subgoal_from_obs']); last=None
        if 'l2_actions' in q:
            cur['S'].append(q['l2_actions']['nn_dist_over_queue_nn']); cur['sat'].append(q['l2_actions']['sat_frac'])
            if q.get('subgoal_from_obs') is not None: last=q
    if len(eps)!=len(succ): return None
    return [(np.mean(e['S']) if e['S'] else np.nan, np.median(e['left']) if e['left'] else np.nan, e['reach0'], bool(s)) for e,s in zip(eps,succ)]
def auc(f,s):
    f=f[~np.isnan(f)]; s=s[~np.isnan(s)]
    if len(f)<3 or len(s)<3: return np.nan,np.nan
    u,p=mannwhitneyu(f,s,alternative='two-sided'); return u/(len(f)*len(s)),p
names=sorted(os.path.basename(f)[:-10] for f in glob.glob(f'{D}/*_p42.jsonl'))
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    ms=[n for n in names if (n.startswith(pre) if pre else not re.match(r'(fourroom|pusht|cube)_',n))]
    allE=[]; fx=None
    for n in ms:
        e=load(n)
        if e is None: continue
        a=np.array([[x[0],x[1],x[2],x[3]] for x in e],float); z=a.copy()
        for c in range(3):
            v=a[:,c]; z[:,c]=(v-np.nanmean(v))/(np.nanstd(v) or 1)
        allE.append((n,a,z))
        if n==f'{pre}l2o_fixed2_fd2': fx=a
    print(f"== {env}: {len(allE)} models, {sum(len(a) for _,a,_ in allE)} tasks")
    for c,nm in enumerate(['unreal actions (S)','waypoint missed (share left)','plan end short of goal, first plan']):
        if fx is not None:
            f=fx[fx[:,3]==0,c]; s=fx[fx[:,3]==1,c]; A,p=auc(f,s); line=f"fixed stride: failed {np.nanmedian(f):.2f} vs solved {np.nanmedian(s):.2f} (AUC {A:.2f}, p {p:.3f}, n {len(f)}/{len(s)})"
        else: line='fixed: n/a'
        Z=np.vstack([z for _,_,z in allE]); f=Z[Z[:,3]==0,c]; s=Z[Z[:,3]==1,c]; A,p=auc(f,s)
        print(f"   {nm:36s} {line} | all models, standardised within model: AUC {A:.2f} p {p:.1e} (n {len(f)}/{len(s)})")
print('--- by model group: per-task medians (mean over models)   S | waypoint share left | plan end short of goal (first plan) | success')
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    for g,arms in [('fixed stride',['l2o_fixed2']),('variable + length loss',['l2o_rand_uni','l2o_rand_uni_ts43','l2o_rand_uni_ts44']),('+ residual',['l2o_fact_uni_resid','l2o_fact_uni_resid_ts43','l2o_fact_uni_resid_ts44'])]:
        v=[]
        for a in arms:
            e=load(f'{pre}{a}_fd2')
            if e is None: continue
            x=np.array([[t[0],t[1],t[2],t[3]] for t in e],float); v.append([np.nanmedian(x[:,0]),np.nanmedian(x[:,1]),np.nanmedian(x[:,2]),100*x[:,3].mean()])
        if v: m=np.mean(v,0); print(f"   {env:9s} {g:24s} n={len(v)}  {m[0]:5.1f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.0f}")
