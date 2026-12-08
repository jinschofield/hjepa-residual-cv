import json,numpy as np
D="/scratch/js16012/hjepa_home/results/diag/"
K=["real action of this state","real action of another state","midway between two real actions","anywhere in the planner's box","chosen by the search"]
for env,pre,name in (("ant","","AntMaze"),("fourroom","fourroom_","FourRoom"),("pusht","pusht_","Push-T"),("cube","cube_","Cube")):
    J=json.load(open(D+f"halluc_{env}.json"))
    for arm,lab in (("l2o_fixed2","fixed"),("l2o_rand_uni","variable"),("l2o_fact_uni_resid","var+resid")):
        L=[J.get(f"{env}/{pre}{arm}{s}") for s in ("","_ts43","_ts44")]; L=[x for x in L if x]
        if not L: print(name,lab,"missing"); continue
        m=lambda f: float(np.mean([f(x) for x in L]))
        print(f"{name} {lab} (n={len(L)})")
        for k in K: print(f"   {k:34s} move size {m(lambda x:x['A'][k]['move_size_rel']):.2f} | move unlike nearby real moves {m(lambda x:x['A'][k]['move_unlike_real_moves_nearby']):.2f} (share beyond real 95th pct {100*m(lambda x:x['A'][k]['share_moves_unlike_any_nearby']):.0f}%) | state off real states {m(lambda x:x['A'][k]['state_offmanifold']):.2f} | code from real {m(lambda x:x['A'][k]['code_dist_to_real']):.1f} | miss of true next {m(lambda x:x['A'][k]['miss_of_true_next']):.3f}")
        print(f"   true next state off real states {m(lambda x:x['A']['true next state (reference)']['state_offmanifold']):.2f} | search: imagined cost {m(lambda x:x['search']['imagined_cost_search']):.3f} vs real action {m(lambda x:x['search']['imagined_cost_real_action']):.3f}, below real in {100*m(lambda x:x['search']['share_search_below_real']):.0f}%")
        print(f"   B per dim: cos model/data {np.round(np.mean([x['B']['cos_model_vs_data_per_dim'] for x in L],0),2)} size model/data {np.round(np.mean([x['B']['size_model_over_data_per_dim'] for x in L],0),2)} | overlap data {m(lambda x:x['B']['overlap_data']):.0f} model {m(lambda x:x['B']['overlap_model_mean_effect']):.0f} | linear R2 of real move on code {m(lambda x:x['B']['linear_r2_of_real_move_on_code']):.2f}")
        print(f"   C plan: imagined cost {m(lambda x:x['C']['imagined_cost_plan']):.3f} vs real actions {m(lambda x:x['C']['imagined_cost_real_actions']):.3f} (below in {100*m(lambda x:x['C']['share_plan_below_real_actions']):.0f}%) | waypoint to true midpoint {m(lambda x:x['C']['waypoint_to_true_midpoint_rel']):.3f} vs real actions {m(lambda x:x['C']['waypoint_real_actions_to_true_midpoint_rel']):.3f} | waypoint off real states {m(lambda x:x['C']['waypoint_offmanifold']):.2f} vs {m(lambda x:x['C']['waypoint_real_actions_offmanifold']):.2f} | plan code from real {m(lambda x:x['C']['plan_code_dist_to_real']):.1f}")
