"""Dec 7: FourRoom task success for the partial stored-set swaps, per model seed, and (MOVES=1, needs torch: run inside a job) the size of the moves in executed plans.
usage: q2parts_table.py            (success only, no torch)        MOVES=1 python q2parts_table.py   (also wplog moves -> results/diag/q2parts_moves.json)"""
import glob, json, os, re
H = "/scratch/js16012/hjepa_home/results"; ARMS = ["fourroom_l2o_rand_uni", "fourroom_l2o_rand_uni_ts43", "fourroom_l2o_rand_uni_ts44"]; TAGS = ["wp", "q2", "q2m", "q2b", "q2mb", "q2s"]
NAME = {"wp": "unchanged", "q2": "whole length-2 set", "q2m": "mean only", "q2b": "box only", "q2mb": "mean and box", "q2s": "noise size only"}
def succ(arm, tag):
    d = f"{H}/{arm}_fd2/{tag}/p42"; f = d + "/metrics.yaml"
    if os.path.exists(f):
        m = re.search(r"success_rate:\s*([0-9.]+)", open(f).read()); return float(m.group(1)), 50, True
    cs = [json.load(open(c)) for c in glob.glob(d + "/chunks/*.json")]; ok = [bool(x) for c in cs for x in c.get("episode_successes", [])]
    return (100.0 * sum(ok) / len(ok) if ok else None), len(ok), False
fm = lambda v: "-" if v is None else "%.0f" % v
print("%-20s %s  mean (range)" % ("setting", "  ".join("%-14s" % a.replace("fourroom_l2o_", "") for a in ARMS))); S = {}
for t in TAGS:
    r = [succ(a, t) for a in ARMS]; S[t] = r; full = [x[0] for x in r if x[2]]
    print("%-20s %s  %s" % (NAME[t], "  ".join("%-14s" % (fm(x[0]) + ("" if x[2] else " (%d/50 tasks)" % x[1])) for x in r), ("%.1f (%.0f-%.0f)" % (sum(full) / len(full), min(full), max(full)) + ("" if len(full) == 3 else " [%d seeds complete]" % len(full))) if full else "-"))
if os.environ.get("MOVES"):
    import torch, statistics as st_
    unit = {a: json.load(open(f"{H}/diag/planspread_fourroom.json"))[a]["step_true"] for a in ARMS}; n = lambda x: float(x.flatten().norm()); out = {}
    print("\nMoves in executed plans (median over tasks of the per-task mean over planning calls up to success; real length-2 moves; share = of the current distance to the goal)")
    for t in TAGS:
        row = {}
        for a in ARMS:
            d = f"{H}/{a}_fd2/{t}/p42"; per = []
            for f in sorted(glob.glob(d + "/wplog/tasks_*.pt")):
                c = d + "/chunks/" + os.path.basename(f).replace(".pt", ".json")
                if not os.path.exists(c): continue
                m = json.load(open(c)); ok = bool(m["episode_successes"][0]); sts = m.get("steps_to_success", [None])[0]
                recs = sorted(torch.load(f, weights_only=False), key=lambda r: r["steps_taken"])
                if ok and sts is not None and sts == sts: recs = [r for r in recs if r["steps_taken"] <= sts]
                recs = [r for r in recs if "wend" in r and "w1" in r and r.get("n_pred", 0) > 1]
                if not recs: continue
                q = lambda r: dict(first=n(r["w1"] - r["o"]) / unit[a], mean=n(r["wend"] - r["o"]) / (r["n_pred"] - 1) / unit[a], end_share=n(r["wend"] - r["o"]) / max(n(r["g"] - r["o"]), 1e-8), end_left=n(r["wend"] - r["g"]) / max(n(r["g"] - r["o"]), 1e-8))
                qs = [q(r) for r in recs]; per.append(dict(success=ok, calls=len(recs), first_call=qs[0], **{k: sum(x[k] for x in qs) / len(qs) for k in qs[0]}))
            if per: row[a] = dict(n=len(per), success=100 * sum(p["success"] for p in per) / len(per), **{k: st_.median([p[k] for p in per]) for k in ("first", "mean", "end_share", "end_left")}, first_call_first=st_.median([p["first_call"]["first"] for p in per]), first_call_mean=st_.median([p["first_call"]["mean"] for p in per]))
        out[t] = row
        g = lambda k: (lambda v: "-" if not v else "%.2f (%.2f-%.2f)" % (sum(v) / len(v), min(v), max(v)))([row[a][k] for a in row])
        print("%-20s seeds %d | first move %s | mean net move per step %s | plan end, share of distance %s | share left at plan end %s | first call: first move %s" % (NAME[t], len(row), g("first"), g("mean"), g("end_share"), g("end_left"), g("first_call_first")))
    json.dump(out, open(f"{H}/diag/q2parts_moves.json", "w"), indent=1)
