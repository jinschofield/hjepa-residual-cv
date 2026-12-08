"""Dec 6: success numbers for the advisor deck. Mean over planner seeds per training seed, then mean and list over training seeds."""
import glob, json, re
R = "/scratch/js16012/hjepa_home/results"
ENVS = {"ant": ("", "ant_l2_seg"), "fourroom": ("fourroom_", "fourroom_l2_seg"), "pusht": ("pusht_", "pusht_l2_seg"), "cube": ("cube_", "cube_l2_seg")}
ARMS = ["fixed2", "fact_fixed2_resid", "rand_uni", "fact_uni_resid", "rand_uni_nd", "geo0.5_nd", "rand_short"]
def mean_of(path_glob):
    v = []
    for m in glob.glob(path_glob):
        x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
        if x: v.append(float(x.group(1)))
    return sum(v) / len(v) if v else None, len(v)
out = {}
for env, (pre, cfg) in ENVS.items():
    for arm in ARMS:
        for c in [cfg, cfg + "_d5", cfg + "_d7", cfg + "_o100", cfg + "_o150", cfg + "_o200"]:
            per = []
            for ts in ("", "_ts43", "_ts44"):
                m, n = mean_of("%s/%sl2o_%s%s_fd2/%s/p*/metrics.yaml" % (R, pre, arm, ts, c))
                if m is not None: per.append(round(m, 1))
            if per:
                out["%s/%s/%s" % (env, arm, c)] = {"mean": round(sum(per) / len(per), 1), "seeds": per}
for k in sorted(out):
    print("%-44s mean %5.1f  per training seed %s" % (k, out[k]["mean"], out[k]["seeds"]))
json.dump(out, open("/scratch/js16012/hjepa_talks/advisor_numbers.json", "w"), indent=1)
