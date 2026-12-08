import json
d=json.load(open("/scratch/js16012/hjepa_home/results/diag/bypass2.json"))
f=lambda v:" ".join("%6.2f"%x for x in v)
for k,r in d.items():
    print("%-40s %-6s full[%s] cond %7.1f"%(k[-40:],r["mode"],f(r["jac_full"]),r["jac_full_cond"])+(" | eps[%s] delta[%s] fit %.3f noDelta %.3f"%(f(r["jac_eps"]),f(r["jac_delta"]),r["fit_rel"],r["fit_rel_without_delta"]) if r["factored"] else " | fit %.3f"%r["fit_rel"]))
    print("%-40s        shuffle-rise[%s] latvar[%s] trueR2[%s] all %.3f"%("",f(r["shuffle_error_rise"]),f(r["latent_variance_share"]),f(r["true_change_r2_by_direction"]),r["true_change_r2_all_directions"]))
