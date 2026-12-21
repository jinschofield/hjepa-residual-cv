"""Dec 5: the duration-head mechanism file as one table (diag_durmech.py output).

On unseen segments of true length 1, 2, 3.  'held2' = the planner's regime: the length input is held at 2, so only the
4-number action code can say how long the segment is.  'true' = the length input is the true length.
  size   imagined move size / real move size, per true length (1.0 = the code alone carries how far the move goes)
  miss   squared distance from the imagined to the true next state / squared real move, per true length
  probe  held-out accuracy of reading the length from the code alone (chance 0.33)
"""
import json
import sys

H = "/scratch/js16012/hjepa_home/results/diag"
for env in sys.argv[1:] or ["ant", "fourroom", "pusht", "cube"]:
    R = json.load(open("%s/durmech_%s.json" % (H, env)))
    print("== %s" % env)
    print("  %-34s %5s | held2 size 1/2/3     | true size 1/2/3      | held2 miss 1/2/3     | true miss 1/2/3      | real move 1/2/3" % ("model", "probe"))
    for a, r in R.items():
        f = lambda d: " ".join("%5.2f" % d[k] for k in ("1", "2", "3"))
        print("  %-34s %5.2f | %s    | %s    | %s    | %s    | %s" % (
            a, r["probe_len_acc"], f(r["held2"]["size"]), f(r["true_dur"]["size"]), f(r["held2"]["miss"]), f(r["true_dur"]["miss"]),
            " ".join("%5.1f" % r["real_move_by_len"][k] for k in ("1", "2", "3"))))
