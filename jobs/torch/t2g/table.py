"""Dec 13 T2G study: per-planner-seed table (env x method) and paired task bootstraps of the pre-registered contrasts
(t2g_both_prediction_dec13.md). Light: reads metrics.yaml only. Writes t2g_table.json next to this file."""
import json, os, sys
import numpy as np, yaml
H = "/scratch/js16012/hjepa_home/results"; B = "/scratch/js16012/burst_results"; HERE = os.path.dirname(os.path.abspath(__file__))
TW = {"ant": ("l2o_fixed2_fd2", "l2o_fact_uni_resid_fd2"), "fourroom": ("fourroom_l2o_fixed2_fd2", "fourroom_l2o_fact_uni_resid_fd2"),
      "pusht": ("pusht_l2o_fixed2_fd2", "pusht_l2o_fact_uni_resid_fd2"), "cube": ("cube_l2o_fixed2_fd2", "cube_l2o_fact_uni_resid_fd2")}
# task set -> (env, plain/both no-head dir, tag base for the new head runs, plain+QRL dir, c6-style overrides)
TASKS = {
  "AntMaze normal":   ("ant", "ant_l2_seg", "ant_l2_seg", f"{B}/l2o_fixed2_fd2/ant_l2_seg_dc_qrl"),
  "FourRoom normal":  ("fourroom", "fourroom_l2_seg", "fourroom_l2_seg", f"{B}/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_qrl"),
  "Push-T normal":    ("pusht", "pusht_l2_seg", "pusht_l2_seg", f"{H}/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_qrl"),
  "Cube normal":      ("cube", "cube_l2_seg", "cube_l2_seg", f"{H}/cube_l2o_fixed2_fd2/cube_l2_seg_dc_qrl"),
  "AntMaze 5 cells":  ("ant", "ant_l2_seg_d5", "ant_l2_seg_d5", f"{B}/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl"),
  "AntMaze 6 cells":  ("ant", None, "ant_l2_seg_c6", f"{H}/l2o_fixed2_fd2/ant_l2_seg_c6_dc_qrl"),
  "FourRoom 3 doors": ("fourroom", "cpu_c3", "far_c3", f"{B}/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl"),
}


def dirs(task):
    env, nohead, tag, pq = TASKS[task]; p, b = TW[env]
    d = {"plain": f"{H}/{p}/{nohead}" if nohead else f"{B}/{p}/ant_l2_seg_c6_burst",
         "plain + QRL": pq,
         "plain + T2G": f"{H}/{p}/{tag}_dc_t2g",
         "both": f"{H}/{b}/{nohead}" if nohead else f"{B}/{b}/ant_l2_seg_c6_burst",
         "both + QRL": f"{H}/{b}/{tag}_dc_qrl",
         "both + T2G": f"{H}/{b}/{tag}_dc_t2g"}
    return d


def load(d):
    out = {}
    for s in (42, 43, 44):
        f = f"{d}/p{s}/metrics.yaml"
        if os.path.exists(f):
            m = yaml.safe_load(open(f)); out[s] = (float(m["success_rate"]), np.array(m["episode_successes"], dtype=float))
    return out


def boot(a, b, n=10000, seed=0):
    """a, b: dict seed -> (rate, per-task array). Paired task bootstrap of mean(a) - mean(b), per-task success averaged over planner seeds."""
    if not a or not b: return None
    A = np.mean([v[1] for v in a.values()], 0); Bb = np.mean([v[1] for v in b.values()], 0)
    if len(A) != len(Bb): return None
    r = np.random.default_rng(seed); idx = r.integers(0, len(A), (n, len(A))); diff = (A[idx] - Bb[idx]).mean(1) * 100
    return {"diff": round(float((A - Bb).mean() * 100), 1), "lo": round(float(np.percentile(diff, 2.5)), 1), "hi": round(float(np.percentile(diff, 97.5)), 1),
            "seeds": [len(a), len(b)]}


def verdict(c, up="better", down="worse"):
    if c is None: return "n/a"
    if c["diff"] >= 5 and c["lo"] > 0: return up
    if c["diff"] <= -5 and c["hi"] < 0: return down
    return "tie / no change"


def main():
    res, rows = {}, []
    meths = ["plain", "plain + QRL", "plain + T2G", "both", "both + QRL", "both + T2G"]
    for t in TASKS:
        D = dirs(t); L = {m: load(D[m]) for m in meths}; res[t] = {"dirs": D}
        cells = {}
        for m in meths:
            v = L[m]; rates = [v[s][0] for s in (42, 43, 44) if s in v]
            cells[m] = {"per_seed": {s: v[s][0] for s in v}, "mean": round(float(np.mean(rates)), 1) if rates else None}
        res[t]["cells"] = cells
        C = {"V1 plain+T2G - plain": boot(L["plain + T2G"], L["plain"]),
             "V2 both - plain+T2G": boot(L["both"], L["plain + T2G"]),
             "V3 both+QRL - both": boot(L["both + QRL"], L["both"]),
             "V3b both+QRL - plain+QRL": boot(L["both + QRL"], L["plain + QRL"]),
             "V4 both+T2G - both": boot(L["both + T2G"], L["both"]),
             "plain+T2G - plain+QRL": boot(L["plain + T2G"], L["plain + QRL"])}
        res[t]["contrasts"] = {k: (dict(v, verdict=verdict(v)) if v else None) for k, v in C.items()}
    json.dump(res, open(f"{HERE}/t2g_table.json", "w"), indent=1)
    fmt = lambda c: "-" if c["mean"] is None else "/".join(f"{c['per_seed'][s]:.0f}" for s in sorted(c["per_seed"])) + f" = {c['mean']:.1f}"
    print("| task | " + " | ".join(meths) + " |"); print("|---" * (len(meths) + 1) + "|")
    for t in TASKS: print(f"| {t} | " + " | ".join(fmt(res[t]['cells'][m]) for m in meths) + " |")
    print()
    for t in TASKS:
        for k, v in res[t]["contrasts"].items():
            if v: print(f"{t:18s} {k:28s} {v['diff']:+6.1f} [{v['lo']:+6.1f}, {v['hi']:+6.1f}] seeds {v['seeds']} -> {v['verdict']}")


if __name__ == "__main__":
    main()


# ---------------- phase 2: QRL under reduced coverage (AntMaze, seed 42) ----------------
COV_MODELS = {"plain": "l2o_fixed2_fd2", "both": "l2o_fact_uni_resid_fd2", "residual": "l2o_fact_fixed2_resid_fd2", "length loss": "l2o_rand_uni_fd2"}


def cov_dir(m, pct, cfg):
    tw = COV_MODELS[m]
    if pct == 100 and m == "plain": return f"{B}/{tw}/{cfg}_dc_qrl"
    if pct == 100 and m in ("both", "length loss"): return f"{H}/{tw}/{cfg}_dc_qrl"                  # phase-1 run c / llqrl study
    return f"{H}/{tw}/{cfg}_dc_qrl_f{pct}"


def cov_main():
    res = {}; fmt = lambda v: "-" if not v else "/".join(f"{v[s][0]:.0f}" for s in sorted(v)) + f" = {np.mean([x[0] for x in v.values()]):.1f}"
    for cfg in ("ant_l2_seg", "ant_l2_seg_d5"):
        L = {(m, p): load(cov_dir(m, p, cfg)) for m in COV_MODELS for p in (100, 25, 10)}
        print(f"\n{cfg}\n| model | 100% | 25% | 10% |\n|---|---|---|---|")
        for m in COV_MODELS: print(f"| {m} + QRL | " + " | ".join(fmt(L[(m, p)]) for p in (100, 25, 10)) + " |")
        C = {"P1 plain f10 - f100": boot(L[("plain", 10)], L[("plain", 100)]), "P1 plain f25 - f100": boot(L[("plain", 25)], L[("plain", 100)])}
        for p in (100, 25, 10):
            for m in ("both", "residual", "length loss"): C[f"P2/3 {m} - plain @{p}"] = boot(L[(m, p)], L[("plain", p)])
        for k, v in C.items():
            if v: print(f"  {k:30s} {v['diff']:+6.1f} [{v['lo']:+6.1f}, {v['hi']:+6.1f}] seeds {v['seeds']}")
        res[cfg] = {"cells": {f"{m}|{p}": {s: L[(m, p)][s][0] for s in L[(m, p)]} for (m, p) in L}, "contrasts": C, "dirs": {f"{m}|{p}": cov_dir(m, p, cfg) for m in COV_MODELS for p in (100, 25, 10)}}
    json.dump(res, open(f"{HERE}/cov_table.json", "w"), indent=1)


if __name__ == "__main__" and "--cov" in sys.argv:
    cov_main()
