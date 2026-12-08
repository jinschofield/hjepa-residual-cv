"""Dec 5: success per model and evaluation set. Usage: python succ_table_dec5.py PREFIX REGEX
Prints, for every result folder PREFIX + name matching REGEX, each evaluation set with
the per-planner-seed success and the mean.
"""
import glob
import os
import re
import sys

R = "/scratch/js16012/hjepa_home/results"
pre, pat = sys.argv[1], re.compile(sys.argv[2])
for d in sorted(glob.glob("%s/%s*" % (R, pre))):
    name = os.path.basename(d)
    if not pat.search(name):
        continue
    for cfg in sorted(os.listdir(d)):
        v = []
        for m in sorted(glob.glob("%s/%s/p*/metrics.yaml" % (d, cfg))):
            x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
            if x:
                v.append(float(x.group(1)))
        if v:
            print("%-46s %-24s n=%d mean=%5.1f  %s" % (name, cfg, len(v), sum(v) / len(v), " ".join("%.0f" % a for a in v)))
