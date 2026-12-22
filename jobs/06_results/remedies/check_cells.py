"""Blind checks of the finished baseline cells (Section 6.6): they print counts and settings, and they never print a success value.

For each environment and remedy the script prints
  - how many of the three planner seeds have a metrics file, and how many tasks are saved,
  - GRASP and ACID: how many level-2 and level-1 planner records carry the GRASP key, and the step budget in the GRASP records,
  - whether the saved evaluation config equals the config of the plain run apart from the output folder,
  - the line of the log that proves that the remedy was active (ACID: the inverse model and lambda; GRASP: the switches; Skill-JEPA: the prior start).
Run it with a python that has pyyaml, from any folder:  python check_cells.py [results root] [second results root ...]
"""
import glob, json, os, re, sys

ROOTS = sys.argv[1:] or ["/scratch/js16012/hjepa_home/results"]
LOGS = ["/scratch/js16012/H-JEPA_official/logs", "/scratch/js16012/tmp/bl22/grasp/logs", "/scratch/js16012/tmp/bl22/acid/logs", "/scratch/js16012/tmp/bl22/skill/logs"]
ENVS = [("ant", "", "ant_l2_seg"), ("fourroom", "fourroom_", "fourroom_l2_seg"), ("pusht", "pusht_", "pusht_l2_seg"),
        ("cube", "cube_", "cube_l2_seg"), ("scene", "scene_", "scene_l2_seg"), ("reacher", "reacher_", "reacher_l2_seg_o100")]
CELLS = [("plain check", "{p}l2o_fixed2_fd2/{c}_b22plain", None), ("AWM", "{p}l2o_fixed2_awm_fd2/{c}", None),
         ("ACID", "{p}l2o_fixed2_fd2/{c}_acid", "acid"), ("GRASP 750", "{p}l2o_fixed2_fd2/{c}_k750_grasp", "grasp750"),
         ("GRASP 150", "{p}l2o_fixed2_fd2/{c}_grasp", "grasp150"), ("Skill-JEPA", "{p}l2o_fixed2_skill_fd2/{c}", "skill"),
         ("Skill-JEPA, box of the prior", "{p}l2o_fixed2_skill_fd2/{c}_priorbox", "skillprior")]


def records(folder):
    n_tasks, kinds, steps = 0, {}, set()
    for f in glob.glob(folder + "/p4[234]/chunks/tasks_*.json"):
        d = json.load(open(f)); n_tasks += len(d.get("episode_successes", []))
        for r in d.get("solve_records", []):
            k = (int(r.get("level", -1)), "grasp" in r); kinds[k] = kinds.get(k, 0) + 1
            if isinstance(r.get("grasp"), dict) and "lifted_steps" in r["grasp"]: steps.add(r["grasp"]["lifted_steps"])
    return n_tasks, kinds, steps


def config_diff(plain, folder):
    a, b = plain + "/p42/eval_config.yaml", folder + "/p42/eval_config.yaml"
    if not (os.path.exists(a) and os.path.exists(b)): return "config not compared"
    la, lb = open(a).read().splitlines(), open(b).read().splitlines()
    d = [x for x, y in zip(la, lb) if x != y] if len(la) == len(lb) else ["different length"]
    return "config equals plain apart from %d line(s): %s" % (len(d), "; ".join(s.strip()[:40] for s in d[:3]))


def proof(kind, env):
    pat = {"acid": r"b22_acid_%s" % env, "grasp750": r"b22_grasp750_%s" % env, "grasp150": r"b22_grasp_%s" % env,
           "skill": r"b22_skill_eval_%s" % env, "skillprior": r"b22_skill_priorbox_%s" % env}[kind]
    key = {"acid": "ACID", "grasp750": "GRASP", "grasp150": "GRASP", "skill": "skill prior", "skillprior": "skill prior"}[kind]; out = []
    for L in LOGS:
        for f in sorted(glob.glob(L + "/*.out")):
            if not re.search(pat, os.path.basename(f)): continue
            lines = [l for l in open(f, errors="ignore") if key in l and "success" not in l.lower()]
            if lines: out.append("%s: %d line(s) with '%s', first: %s" % (os.path.basename(f), len(lines), key, lines[0].strip()[:150]))
    return out


for root in ROOTS:
    print("== results root", root)
    for env, p, c in ENVS:
        plain = "%s/%sl2o_fixed2_fd2/%s" % (root, p, c)
        for name, pat, kind in CELLS:
            folder = root + "/" + pat.format(p=p, c=c)
            if not os.path.isdir(folder): continue
            n_m = len(glob.glob(folder + "/p4[234]/metrics.yaml")); n_tasks, kinds, steps = records(folder)
            print("%-8s %-28s metrics %d/3, tasks saved %d/150, planner records (level, GRASP key): %s%s | %s"
                  % (env, name, n_m, n_tasks, sorted(kinds.items()), (", lifted steps %s" % sorted(steps)) if steps else "", config_diff(plain, folder)))
            if kind and root == ROOTS[0]:
                for line in proof(kind, env)[-2:]: print("           log", line)
