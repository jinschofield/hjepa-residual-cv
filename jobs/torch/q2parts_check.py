"""Fails (exit 1) unless every smoke setting ran (rc=0, a success_rate line) and its "wplog queue override parts" line shows exactly the intended parts
taken from the override file, in the flags AND in the numbers (used == override for named parts, used == own for the others), and both planner callers
(start statistics, clip box) were served.  usage: q2parts_check.py SMOKE_LOG"""
import re, sys
log = open(sys.argv[1]).read(); want = {"q2m": {"mean"}, "q2b": {"box"}, "q2mb": {"mean", "box"}, "q2s": {"std"}}; ok = True
vec = lambda s: [float(x) for x in s.split()]
for tag, parts in want.items():
    m = re.search(rf"== SMOKE {tag} parts=\S+\n(.*?)== END {tag} rc=(\d+)", log, re.S)
    if not m: print(tag, "FAIL: block missing"); ok = False; continue
    body, rc = m.group(1), int(m.group(2)); errs = []
    if rc != 0: errs.append(f"rc={rc}")
    if "success_rate" not in body: errs.append("no success_rate line")
    if re.search(r"Traceback|Killed", body): errs.append("traceback or kill")
    ln = re.search(r"wplog queue override parts: (.*)", body)
    if not ln: errs.append("no parts line")
    else:
        flags = dict(re.findall(r"(mean|std|box)=(own|override)", ln.group(1)))
        for k in ("mean", "std", "box"):
            exp = "override" if k in parts else "own"
            if flags.get(k) != exp: errs.append(f"flag {k}={flags.get(k)} expected {exp}")
            name = "box width" if k == "box" else k
            g = re.search(rf"{name} used \[(.*?)\] own \[(.*?)\] override \[(.*?)\]", ln.group(1))
            if not g: errs.append(f"no numbers for {k}"); continue
            used, own, ov = map(vec, g.groups()); src = ov if k in parts else own; other = own if k in parts else ov
            d_src = max(abs(a - b) for a, b in zip(used, src)); d_oth = max(abs(a - b) for a, b in zip(used, other))
            if d_src > 2e-3: errs.append(f"{k}: used differs from {exp} by {d_src:.4f}")
            if d_oth < 1e-2: errs.append(f"{k}: own and override are too close to tell apart ({d_oth:.4f})")
        print(tag, "line:", ln.group(1)[:400])
    for c in ("-> stats", "-> box"):
        if c not in body: errs.append(f"planner caller not served: {c}")
    if "-> own" in body: print(tag, "note: another caller received the model's own queue")
    sr = re.findall(r"success_rate[: ]+([0-9.]+)", body)
    print(tag, "PASS" if not errs else "FAIL: " + "; ".join(errs), "| success lines:", sr); ok &= not errs
print("CHECK", "PASSED" if ok else "FAILED"); sys.exit(0 if ok else 1)
