"""Dec 1: Push-T. Which tasks does the first plan stop short on?  Per task: how far the block must move and turn (from the reference route), against the
first plan's shortfall and success, for the plain model and for all three changes."""
import torch, numpy as np, json, os, yaml
from scipy.stats import spearmanr
D='/scratch/js16012/hjepa_home/results/diag/ambition_l2'
d=torch.load("/scratch/js16012/H-JEPA_official/h_jepa/assets/eval_trajs/pusht/goal_offset_75_val.pt", map_location="cpu", weights_only=False)["data"]; st=[np.asarray(t["state"],np.float32) for t in d]
blk=np.array([np.linalg.norm(s[-1,2:4]-s[0,2:4]) for s in st]); ang=np.array([abs(((s[-1,4]-s[0,4]+np.pi)%(2*np.pi))-np.pi) for s in st]); agt=np.array([np.linalg.norm(s[-1,:2]-s[0,:2]) for s in st])
# contact phases: runs of steps in which the block moves, separated by at least 3 still steps
def pushes(s):
    mv=(np.linalg.norm(np.diff(s[:,2:4],axis=0),axis=1)>0.5)|(np.abs(np.diff(s[:,4]))>0.01); n=0; still=3
    for m in mv:
        if m:
            if still>=3: n+=1
            still=0
        else: still+=1
    return n
npush=np.array([pushes(s) for s in st]); print("tasks",len(st),"| block move median %.0f | turn median %.2f rad | pushes: "%(np.median(blk),np.median(ang)), {int(k):int((npush==k).sum()) for k in np.unique(npush)})
def load(name):
    mp=f'{D}/{name}_p42_eval/metrics.yaml'
    if not os.path.exists(mp): return None
    succ=np.array(yaml.safe_load(open(mp))['episode_successes'],float); r0=[]
    for l in open(f'{D}/{name}_p42.jsonl'):
        q=json.loads(l)
        if q['steps_taken']==0 and q['call_idx']==0: r0.append(np.sqrt(q['planned_final_to_goal'])/np.sqrt(q['obs_goal_dist']) if q.get('planned_final_to_goal') is not None else np.nan)
    return (np.array(r0),succ) if len(r0)==len(st) else None
for lab,arms in [('plain',['pusht_l2o_fixed2']),('length loss',['pusht_l2o_rand_uni','pusht_l2o_rand_uni_ts43','pusht_l2o_rand_uni_ts44']),('all three',['pusht_l2o_fact_uni_resid','pusht_l2o_fact_uni_resid_ts43','pusht_l2o_fact_uni_resid_ts44'])]:
    L=[x for x in (load(a+'_fd2') for a in arms) if x is not None]
    if not L: print(lab,'no log'); continue
    r0=np.nanmean([x[0] for x in L],0); sc=np.mean([x[1] for x in L],0); short=r0>0.3
    print(f"== {lab} ({len(L)} models): first plan leaves more than 30% of the goal distance on {int(short.sum())} of {len(st)} tasks; success on those {100*sc[short].mean() if short.any() else float('nan'):.0f}%, on the rest {100*sc[~short].mean():.0f}%")
    for nm,x in [('block move',blk),('block turn',ang),('agent displacement',agt),('number of pushes',npush.astype(float))]:
        rho,p=spearmanr(x,r0); print(f"   shortfall against {nm:20s}: rank correlation {rho:+.2f} (p {p:.3f}) | median {nm} on short tasks {np.median(x[short]) if short.any() else float('nan'):.2f}, on the rest {np.median(x[~short]):.2f}")
    for k in np.unique(npush): m=npush==k; print(f"   tasks needing {int(k)} pushes: n {int(m.sum()):2d} | mean shortfall {np.nanmean(r0[m]):.2f} | solved {100*sc[m].mean():.0f}%")
