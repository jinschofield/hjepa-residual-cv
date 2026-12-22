"""Dec 22: time of one level-2 planning call for the plain gradient planner and for each published remedy.
Reads the planner records that every evaluation saves (results/<model>/<config>/p4[234]/chunks/tasks_*.json, key solve_records)
and the node name from the job log. Prints one line per cell and writes report/data/planner_cost_dec22.json.
It reads no success value.
usage: planner_cost.py"""
import glob, json, os, re, statistics
H = "/scratch/js16012/hjepa_home/results"; L = "/scratch/js16012/H-JEPA_official/logs"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../report/data/planner_cost_dec22.json")
GPU = {"gh": "H200", "ga": "A100", "gl": "L40S"}
# cell name, results folder, pattern of its job log
CELLS = []
for e, p in [("ant", ""), ("fourroom", "fourroom_"), ("pusht", "pusht_"), ("cube", "cube_"), ("scene", "scene_")]:
    c = f"{e}_l2_seg"
    CELLS += [(e, "plain (code of Dec 22)", f"{p}l2o_fixed2_fd2/{c}_b22plain", f"b22_plain_{e}_"),
              (e, "plain (code of Dec 22), H200", f"{p}l2o_fixed2_fd2/{c}_b22plainh", f"b22_plainh_{e}_"),
              (e, "AWM", f"{p}l2o_fixed2_awm_fd2/{c}", f"b22_awm_eval_{e}_"),
              (e, "ACID", f"{p}l2o_fixed2_fd2/{c}_acid", f"b22_acid_{e}_"),
              (e, "GRASP 750", f"{p}l2o_fixed2_fd2/{c}_k750_grasp", f"b22_grasp750_{e}"),
              (e, "GRASP 150", f"{p}l2o_fixed2_fd2/{c}_grasp", f"b22_grasp_{e}_"),
              (e, "Skill-JEPA", f"{p}l2o_fixed2_skill_fd2/{c}", f"b22_skill_eval_{e}_")]

def node(pattern):
    """GPU types of the nodes that the job logs of this cell name (the newest log of each job name)."""
    kinds = set()
    for f in sorted(glob.glob(f"{L}/{pattern}*.out"), key=os.path.getmtime):
        try: head = open(f, errors="ignore").read(4000)
        except OSError: continue
        for m in re.findall(r"\bnode (g[hal])\d+", head): kinds.add(GPU[m])
    return sorted(kinds)

res = []
for e, name, rel, pat in CELLS:
    t2, t1, it2, ns2, steps = [], [], [], set(), set()
    for f in glob.glob(f"{H}/{rel}/p4[234]/chunks/tasks_*.json"):
        for r in json.load(open(f)).get("solve_records", []):
            if r.get("level") == 2:
                t2.append(float(r["wall_clock"])); ns2.add(r.get("num_samples"))
                n = r.get("n_iters"); it2 += [x for x in (n if isinstance(n, list) else [n]) if isinstance(x, (int, float))]
                if "grasp_steps" in r: steps.add(r["grasp_steps"])
            elif r.get("level") == 1: t1.append(float(r["wall_clock"]))
    if not t2: continue
    row = dict(env=e, cell=name, folder=rel, gpu=node(pat), level2_calls=len(t2), level2_median_s=round(statistics.median(t2), 2),
               level2_mean_s=round(statistics.fmean(t2), 2), level1_median_s=round(statistics.median(t1), 2) if t1 else None,
               level2_candidates=sorted(x for x in ns2 if x is not None), level2_median_iterations=statistics.median(it2) if it2 else None)
    res.append(row)
    print("%-8s %-30s gpu %-12s level-2 calls %5d  median %6.2f s  mean %6.2f s | level-1 median %s s | candidates %s, iterations %s"
          % (e, name, ",".join(row["gpu"]) or "?", row["level2_calls"], row["level2_median_s"], row["level2_mean_s"], row["level1_median_s"], row["level2_candidates"], row["level2_median_iterations"]))
json.dump(res, open(OUT, "w"), indent=1); print("wrote", os.path.normpath(OUT))
