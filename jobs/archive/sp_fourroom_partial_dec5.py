"""Dec 5: FourRoom action-prior evaluations are partly done (chunked, one task per chunk). Compare success on the finished tasks only
with the same tasks, same planner seed, without the prior. Chunk files: <cfg>/p<seed>/chunks/tasks_<a>-<b>.json."""
import glob, json, os, re
R = "/scratch/js16012/hjepa_home/results"
def per_task(d):
    out = {}
    for c in glob.glob(d + "/chunks/tasks_*.json"):
        a = int(re.search(r"tasks_(\d+)-", c).group(1)); v = json.load(open(c)).get("episode_successes") or []
        for k, s in enumerate(v): out[a + k] = bool(s)
    if not out and os.path.exists(d + "/metrics.yaml"):
        m = re.search(r"episode_successes:\n((?:- (?:true|false)\n)+)", open(d + "/metrics.yaml").read())
        if m: out = {k: l.endswith("true") for k, l in enumerate(m.group(1).strip().split("\n"))}
    return out
for arm in ["fourroom_l2o_fixed2_fd2", "fourroom_l2o_fixed2_ts43_fd2", "fourroom_l2o_fixed2_ts44_fd2", "fourroom_l2o_fact_fixed2_resid_fd2"]:
    for v in ["fourroom_l2_seg_spt3100", "fourroom_l2_seg_sput3100"]:
        if not os.path.isdir("%s/%s/%s" % (R, arm, v)): continue
        n = w = wo = 0
        for p in ("p42", "p43", "p44"):
            a = per_task("%s/%s/%s/%s" % (R, arm, v, p)); b = per_task("%s/%s/fourroom_l2_seg/%s" % (R, arm, p))
            for k in a:
                if k in b: n += 1; w += a[k]; wo += b[k]
        if n: print("%-36s %-26s tasks %3d  with prior %5.1f  without %5.1f  diff %+5.1f" % (arm, v, n, 100 * w / n, 100 * wo / n, 100 * (w - wo) / n))
        else: print("%-36s %-26s no overlapping tasks" % (arm, v))
