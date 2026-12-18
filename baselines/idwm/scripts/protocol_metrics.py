"""Two success rules from one evaluation's chunk files (written with HJEPA_TRACE_STATE=1):
  per_step      : the H-JEPA harness rule (success at ANY env step within the budget) = episode_successes;
  plan_boundary : ID-WM's rule (Sec 3.2: "Success is evaluated, and the planner may stop, after each plan is fully executed"): success
                  at the end of some fully executed plan (every plan_len env steps) or at the end of the budget.
Writes <results>/protocol.json. Usage: protocol_metrics.py <results_dir> <budget> <plan_len> [env]"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from idwm.common import SUCCESS_FNS, plan_boundaries


def summarise(results_dir, budget, plan_len, env="pusht"):
    files = sorted(glob.glob(os.path.join(results_dir, "chunks", "tasks_*.json")))
    per_step, boundary, plans = [], [], []
    fn = SUCCESS_FNS.get(env); bnds = plan_boundaries(int(budget), int(plan_len)); has_trace = True
    for f in files:
        c = json.load(open(f)); per_step += [bool(x) for x in c["episode_successes"]]
        tr, gs = c.get("trace_state"), c.get("goal_state")
        if tr is None or gs is None or fn is None:
            has_trace = False; boundary += [None] * len(c["episode_successes"])
        else:
            tr = np.asarray(tr, dtype=np.float64); gs = np.asarray(gs, dtype=np.float64)
            ok = np.stack([fn(tr[:, min(b, tr.shape[1] - 1)], gs) for b in bnds], 1)       # trace[:, i] = state after i steps
            boundary += ok.any(1).tolist()
        recs = c.get("solve_records") or []
        if recs and "hl_plans" in recs[-1]: plans += list(recs[-1]["hl_plans"])
    n = len(per_step)
    out = {"n": n, "budget": int(budget), "plan_len": int(plan_len), "boundaries": bnds,
           "per_step_success_rate": 100.0 * sum(per_step) / max(n, 1),
           "plan_boundary_success_rate": (100.0 * sum(bool(x) for x in boundary) / max(n, 1)) if has_trace else None,
           "mean_hl_plans": float(np.mean(plans)) if plans else None, "per_step": per_step, "plan_boundary": boundary}
    json.dump(out, open(os.path.join(results_dir, "protocol.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    s = summarise(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "pusht")
    print(json.dumps({k: v for k, v in s.items() if not isinstance(v, list)}))
