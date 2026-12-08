"""Informed empowerment against success.  Per level-2 model: E = empowerment of imagined transitions inside the trained range
(mi_inv_pred), O = the imagined move for actions scaled to four times their spread, relative to a real move (anchor disp_x4_median).
Informed empowerment is high E and low O.  Two combined scores, both fixed before looking at the result:
  ratio    E / O
  zdiff    z(E) - z(O), standardised within the environment
Rank correlation of each with success, per environment."""
import json, glob, os, re, math
I = "/scratch/js16012/tmp/info"; A = json.load(open("/scratch/js16012/hjepa_home/results/diag/anchor.json")); succ = {}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p = line.split()
    if len(p) > 4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): succ[(p[0], p[1][:-4])] = float(p[3])
for d in glob.glob("/scratch/js16012/hjepa_home/results/*_fd2"):
    n = os.path.basename(d)[:-4]; env = "ant" if n.startswith("l2o") else n.split("_")[0]
    v = [float(m.group(1)) for f in glob.glob(f"{d}/{env}_l2_seg/p4*/metrics.yaml") for m in [re.search(r"success_rate:\s*([0-9.]+)", open(f).read())] if m]
    if v and (env, n) not in succ: succ[(env, n)] = sum(v) / len(v)
def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0] * len(x)
    for k, i in enumerate(o): r[i] = k
    return r
def sp(a, b):
    ra, rb = rank(a), rank(b); n = len(a); ma, mb = sum(ra) / n, sum(rb) / n
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)); return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / den if den else float("nan")
def z(v):
    m = sum(v) / len(v); s = math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) or 1.0; return [(x - m) / s for x in v]
for env, name in (("ant", "AntMaze"), ("fourroom", "FourRoom"), ("pusht", "Push-T"), ("cube", "Cube")):
    S, E, O = [], [], []
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm = os.path.basename(f).split("__")[1][:-9]; r = json.load(open(f)); a = A.get(f"{env}/{arm}"); s = succ.get((env, arm))
        if s is None or s < 15 or a is None or "mi_inv_pred" not in r: continue
        S.append(s); E.append(r["mi_inv_pred"]); O.append(a["disp_x4_median"])
    if len(S) < 6: print(f"{name}: only {len(S)} models have both measures"); continue
    ratio = [e / max(o, 1e-6) for e, o in zip(E, O)]; zd = [a - b for a, b in zip(z(E), z(O))]
    print(f"{name}: n={len(S)}  empowerment alone {sp(S, E):+.2f} | out-of-range move alone {sp(S, O):+.2f} (negative = inert is better) | INFORMED ratio {sp(S, ratio):+.2f} | INFORMED z-difference {sp(S, zd):+.2f}")
