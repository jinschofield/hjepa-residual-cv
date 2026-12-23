"""Dec 22: collect the results of the four published remedies on the plain top level (training seed 42), at the standard goals and at the two far-goal settings.
Reads metrics.yaml of planner seeds 42/43/44 and writes report/data/baselines_dec22.json. With --tex it also writes the LaTeX rows of the two appendix tables
(tables/remedies_rows_full.tex for Table "remediesfull", tables/remedies_far_rows.tex for Table "remediesfar", and tables/remedies_rows.tex, a short form that no file of
the report uses any more) and puts the rows between the lines BEGIN-<name> and END-<name> of report/appendix.tex (--main-only leaves the appendix file untouched).
The main text shows these results as a figure (make_figure_remedies.py reads the JSON file), so report/main.tex has no such lines and is not changed.

Rules that were filed in docs/baselines_prediction_dec22.md before the results:
- A cell is read from Torch first and from the Cloud Bursting copy second (dagger = measured on Cloud Bursting).
- Reacher was evaluated on Cloud Bursting only (standard tolerance, goals 100 steps ahead).
- GRASP: the value with the authors' 750 steps per planning call where that run finished, else the value with 150 steps (double dagger).
usage: baselines_table.py [--tex]"""
import json, os, sys
import yaml
H = "/scratch/js16012/hjepa_home/results"                      # Torch
B = "/scratch/js16012/burst_results/b22/hjepa_home/results"    # Cloud Bursting, kit b22 (Dec 22); push.sh unpacks the results below hjepa_home (the path without hjepa_home, used until 18:35 on Dec 22, does not exist, so no Bursting cell was read before)
B0 = "/scratch/js16012/burst_results"                          # Cloud Bursting, the December values of plain, residual and RLH-JEPA in Reacher (all from the runs of 6 Dec)
ENVS = [("ant", "", "AntMaze"), ("fourroom", "fourroom_", "FourRoom"), ("pusht", "pusht_", "Push-T"), ("cube", "cube_", "Cube"), ("scene", "scene_", "Scene"), ("reacher", "reacher_", "Reacher")]
def cfg(e): return "reacher_l2_seg_o100" if e == "reacher" else f"{e}_l2_seg"
# key, label, list of (path function, mark) in the order of precedence, in the main table?
ROWS = [
 ("plain", r"\plain", [(lambda e, p: f"{p}l2o_fixed2_fd2/{cfg(e)}", "")], True),
 ("awm", r"\plain\ + AWM", [(lambda e, p: f"{p}l2o_fixed2_awm_fd2/{cfg(e)}", "")], True),
 ("acid", r"\plain\ + ACID", [(lambda e, p: f"{p}l2o_fixed2_fd2/{cfg(e)}_acid", "")], True),
 ("grasp", r"\plain\ + GRASP", [(lambda e, p: f"{p}l2o_fixed2_fd2/{cfg(e)}_k750_grasp", ""), (lambda e, p: f"{p}l2o_fixed2_fd2/{cfg(e)}_grasp", r"$^{\ddagger}$")], True),
 ("skill", r"\plain\ + Skill-JEPA", [(lambda e, p: f"{p}l2o_fixed2_skill_fd2/{cfg(e)}", "")], True),
 ("resid", r"\resid\ (ours)", [(lambda e, p: f"{p}l2o_fact_fixed2_resid_fd2/{cfg(e)}", "")], True),
 ("both", r"\rlh", [(lambda e, p: f"{p}l2o_fact_uni_resid_fd2/{cfg(e)}", "")], False),
 ("grasp750", r"GRASP, 750 steps per call", [(lambda e, p: f"{p}l2o_fixed2_fd2/{cfg(e)}_k750_grasp", "")], False),
 ("grasp150", r"GRASP, 150 steps per call", [(lambda e, p: f"{p}l2o_fixed2_fd2/{cfg(e)}_grasp", "")], False),
 ("skillprior", r"Skill-JEPA, box of the prior", [(lambda e, p: f"{p}l2o_fixed2_skill_fd2/{cfg(e)}_priorbox", "")], False),
 ("plainchk", r"\plain, final code (check)", [(lambda e, p: f"{p}l2o_fixed2_fd2/{cfg(e)}_b22plain", ""), (lambda e, p: f"{p}l2o_fixed2_fd2/{cfg(e)}_b22plainh", "")], False),
]
def roots(key, e):
    """Where a cell may be, in the order of precedence."""
    if e == "reacher" and key in ("plain", "resid", "both"): return [("bursting", B0)]
    return [("torch", H), ("bursting", B)]

def rate(f):
    d = yaml.safe_load(open(f))
    v = d.get("success_rate", d.get("success"))
    return None if v is None else (100.0 * float(v) if float(v) <= 1.0 else float(v))

def read(root, rel):
    vals = {}
    for s in (42, 43, 44):
        f = f"{root}/{rel}/p{s}/metrics.yaml"
        if os.path.exists(f):
            r = rate(f)
            if r is not None: vals[str(s)] = round(r, 1)
    return vals

out = {}
for key, label, cands, in_main in ROWS:
    out[key] = {"label": label, "env": {}}
    for e, p, name in ENVS:
        best = None; seen = []
        for path, mark in cands:                      # precedence 1: the order of the candidate paths (a complete cell wins)
            for where, root in roots(key, e):         # precedence 2: Torch before Cloud Bursting
                vals = read(root, path(e, p))
                if vals: seen.append({"path": path(e, p), "cluster": where, "per_planner_seed": vals})
                if len(vals) == 3 and best is None: best = (vals, path(e, p), where, mark)
        if best is None and seen:                     # no complete cell: the first partial one, shown with its count
            s0 = seen[0]; mark = next(m for pth, m in cands if pth(e, p) == s0["path"]); best = (s0["per_planner_seed"], s0["path"], s0["cluster"], mark)
        vals, rel, where, mark = best if best else ({}, cands[0][0](e, p), None, "")
        out[key]["env"][e] = {"per_planner_seed": vals, "mean": (round(sum(vals.values()) / len(vals), 1) if vals else None), "n": len(vals), "path": rel, "cluster": where, "mark": mark, "all_found": seen}
# Far goals (added on 22 Dec, evening): the two far-goal settings of the success figure, FourRoom at three doors (CPU, folder cpu_c3)
# and AntMaze at five cells (GPU, config ant_l2_seg_d5).  Torch only.  GRASP was not run at far goals (its planning time).
FAR = [("fourroom3", "fourroom_", "FourRoom, three doors", "cpu_c3"), ("ant5", "", "AntMaze, five cells", "ant_l2_seg_d5")]
FAR_ROWS = [("plain", lambda p, t: f"{p}l2o_fixed2_fd2/{t}"), ("awm", lambda p, t: f"{p}l2o_fixed2_awm_fd2/{t}"), ("acid", lambda p, t: f"{p}l2o_fixed2_fd2/{t}_acid"),
            ("grasp", None), ("skill", lambda p, t: f"{p}l2o_fixed2_skill_fd2/{t}"), ("resid", lambda p, t: f"{p}l2o_fact_fixed2_resid_fd2/{t}"),
            ("both", lambda p, t: f"{p}l2o_fact_uni_resid_fd2/{t}"),
            # control (22 Dec, 19:31): the plain model with the final code at five cells in AntMaze, under its own tag.  The plain, residual and
            # combined rows at five cells are from 2 and 3 Dec, and the control tests whether the final code reproduces the plain row.  No such
            # control was run at three doors in FourRoom.
            ("plainchk", lambda p, t: (f"{p}l2o_fixed2_fd2/{t}_b22plain" if p == "" else None))]
for key, path in FAR_ROWS:
    out[key]["far"] = {}
    for e, p, name, tag in FAR:
        rel = path(p, tag) if path else None
        vals = read(H, rel) if rel else {}
        out[key]["far"][e] = {"name": name, "per_planner_seed": vals, "mean": (round(sum(vals.values()) / len(vals), 1) if vals else None), "n": len(vals),
                              "path": rel, "cluster": ("torch" if vals else None), "mark": "", "not_run": rel is None}
here = os.path.dirname(os.path.abspath(__file__))
json.dump(out, open(os.path.join(here, "..", "data", "baselines_dec22.json"), "w"), indent=1)
print("far goals:   " + "".join("%-30s" % n for _, _, n, _ in FAR))
for key, _ in FAR_ROWS:
    cs = []
    for e, _, _, _ in FAR:
        c = out[key]["far"][e]
        cs.append("not run" if c["not_run"] else (("%5.1f %s" % (c["mean"], "/".join(str(int(v)) for v in c["per_planner_seed"].values())) + ("" if c["n"] == 3 else " [%d of 3]" % c["n"])) if c["n"] else "  -  (not finished)"))
    print("%-13s" % key + "".join("%-30s" % c for c in cs))

def dag(c, e): return r"$^{\dagger}$" if (c["cluster"] == "bursting" and e != "reacher") else ""
print("%-30s" % "row" + "".join("%-22s" % n for _, _, n in ENVS) + "mean of the 5 filed envs")
for key, label, _, _ in ROWS:
    cells = []
    for e, p, name in ENVS:
        c = out[key]["env"][e]
        cells.append(("%5.1f %s" % (c["mean"], "/".join(str(int(v)) for v in c["per_planner_seed"].values())) if c["n"] else "  -  (not finished)") + ("" if c["n"] in (0, 3) else " [%d of 3]" % c["n"]) + ("*" if dag(c, e) else "") + ("#" if c["mark"] else ""))
    five = [out[key]["env"][e]["mean"] for e, _, _ in ENVS[:5] if out[key]["env"][e]["n"] == 3]
    print("%-30s" % key + "".join("%-22s" % c for c in cells) + ("%.1f (%d of 5)" % (sum(five) / len(five), len(five)) if five else "-"))
print("* = measured on Cloud Bursting (the Reacher column is from Cloud Bursting in every row); # = GRASP with 150 steps per call")
if "--tex" in sys.argv:
    best = {}
    for e, p, name in ENVS:
        ms = [out[k]["env"][e]["mean"] for k, _, _, im in ROWS if im and out[k]["env"][e]["n"] == 3]
        best[e] = max(ms) if ms else None
    short, full = [], []
    for key, label, _, in_main in ROWS:
        cs, cf = [], []
        for e, p, name in ENVS:
            c = out[key]["env"][e]
            if not c["n"]:
                cs.append("n.f."); cf.append("n.f." if in_main else "--"); continue
            v = "%.1f" % c["mean"]; mark = ("" if c["n"] == 3 else "$^{(%d)}$" % c["n"]) + c["mark"] + dag(c, e)
            cs.append((r"\textbf{%s}" % v if (in_main and c["n"] == 3 and c["mean"] == best[e]) else v) + mark)
            cf.append("%s (%s)%s" % (v, "/".join(str(int(x)) for x in c["per_planner_seed"].values()), mark))
        if key in ("resid", "grasp750"): full.append(r"    \midrule")
        if key == "resid": short.append(r"    \midrule")
        if in_main: short.append("    %s & %s \\\\" % (label, " & ".join(cs)))
        full.append("    %s & %s \\\\" % (label, " & ".join(cf)))
    tdir = os.path.join(here, "..", "tables"); os.makedirs(tdir, exist_ok=True)
    open(os.path.join(tdir, "remedies_rows.tex"), "w").write("\n".join(short) + "\n")
    open(os.path.join(tdir, "remedies_rows_full.tex"), "w").write("\n".join(full) + "\n")
    far = []
    for key, _ in FAR_ROWS:
        cs = []
        for e, _, _, _ in FAR:
            c = out[key]["far"][e]
            cs.append("not run" if c["not_run"] else ("%.1f (%s)" % (c["mean"], "/".join(str(int(x)) for x in c["per_planner_seed"].values())) if c["n"] == 3 else "n.f."))
        if key in ("resid", "plainchk"): far.append(r"    \midrule")
        far.append("    %s & %s \\\\" % (out[key]["label"], " & ".join(cs)))
    open(os.path.join(tdir, "remedies_far_rows.tex"), "w").write("\n".join(far) + "\n")
    print("wrote tables/remedies_rows.tex and tables/remedies_rows_full.tex")
    which = [("main.tex", "remedies_rows", short)] + ([] if "--main-only" in sys.argv else [("appendix.tex", "remedies_rows_full", full), ("appendix.tex", "remedies_far_rows", far)])
    for fname, name, rows in which:
        mt = os.path.join(here, "..", fname); m = open(mt).read()
        b, e_ = "%% BEGIN-%s\n" % name, "%% END-%s\n" % name
        if b not in m: print("no marker for %s in %s (the main text shows the figure)" % (name, fname)); continue
        i = m.index(b) + len(b); j = m.rindex("\n", 0, m.index(e_)) + 1
        m = m[:i] + "\n".join(rows) + "\n" + m[j:]
        open(mt, "w").write(m); print("updated the rows of %s in %s" % (name, fname))
