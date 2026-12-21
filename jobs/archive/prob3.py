import json,glob,numpy as np
H='/scratch/js16012/hjepa_home'; D=f'{H}/results/diag/ambition_l2'
for env,p in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    r=W[f'{p}l2o_fixed2']
    if env=='ant': print('m4 keys',list(r['m4'].keys()),'| m2 keys',list(r['m2'].keys()),'| real keys', list(r['m4'].get('real',{}).keys())[:8])
    def g(reg,who,key):
        v=[W[f'{p}l2o_fixed2{s}'][reg][who][key]['median'] for s in ['','_ts43','_ts44'] if f'{p}l2o_fixed2{s}' in W and who in W[f'{p}l2o_fixed2{s}'][reg] and key in W[f'{p}l2o_fixed2{s}'][reg][who]]
        return round(float(np.mean(v)),2) if v else None
    print(f"{env:9s} W 4-step: search {g('m4','search','wall_off_true')} real {g('m4','real','wall_off_true')} | first waypoint: search {g('m2','search','w1_off_true')} real {g('m2','real','w1_off_true')}")
    rows=[json.loads(l) for l in open(f'{D}/{p}l2o_fixed2_fd2_p42.jsonl')]
    last=None; img=[]; rea=[]; left=[]; amb=[]
    for q in rows:
        if q['steps_taken']==0 and q['call_idx']==0: last=None
        if last is not None and q.get('realised_prev_subgoal_dist') is not None:
            ip=last['obs_goal_dist']-last['subgoal_to_goal']; rp=last['obs_goal_dist']-q['obs_goal_dist']
            img.append(ip/last['obs_goal_dist']); rea.append(rp/last['obs_goal_dist']); left.append(q['realised_prev_subgoal_dist']/last['subgoal_from_obs']); amb.append(last['subgoal_from_obs']/last['obs_goal_dist']); last=None
        if 'l2_actions' in q and q.get('subgoal_to_goal') is not None: last=q
    img,rea,left=np.array(img),np.array(rea),np.array(left)
    S=[q['l2_actions']['nn_dist_over_queue_nn'] for q in rows if 'l2_actions' in q]; sat=[q['l2_actions']['sat_frac'] for q in rows if 'l2_actions' in q]
    pf=[q['planned_final_to_goal']/q['obs_goal_dist'] for q in rows if 'planned_final_to_goal' in q and q['obs_goal_dist']>0]
    print(f"          on task (n={len(img)}): chosen-action distance {np.median(S):.0f}x, coords at box edge {np.median(sat):.2f} | imagined progress to goal by 1st waypoint (share of distance) median {np.median(img):.2f}, realised {np.median(rea):.2f}, share of plans with realised < half of imagined {np.mean(rea<0.5*img):.2f}, share with realised <= 0 {np.mean(rea<=0):.2f} | way to waypoint left {np.median(left):.2f} | plan end to goal left {np.median(pf):.2f}")
