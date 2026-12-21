import subprocess, sys, re, json
DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
T3 = "25287465 25287516 25287454 25287464 25287956 25287957 25287960 25287961 25287963 25287964 25288592 25288593 25288594 25288521 25288522 25288523 25288531 25288535 25288537 25288579 25288526 25288528 25288529".split()
T4 = "25126008 25126010 25126011 25126013 25126015 25126016 25122267 25112724 25112726 25112728 25112730 25112737 25112741 25112743 25112745 25112747 25112749 25112750 25112752 25112753 25112754".split()
ids = T3 + T4
out = subprocess.run(["sacct", "-j", ",".join(ids), "-X", "-n", "-P", "--format=JobID,WorkDir,SubmitLine%4000"], capture_output=True, text=True, timeout=120).stdout
info = {}
for l in out.splitlines():
    j, wd, sl = l.split("|", 2); info[j] = (wd, sl)
live = set(subprocess.run(["squeue", "-u", "js16012", "-h", "-o", "%i"], capture_output=True, text=True, timeout=60).stdout.split())
missing = [j for j in ids if j not in info or j not in live]; print("not pending or unknown:", missing)
ids = [j for j in ids if j in info and j in live]
def parse(sl):
    m = re.match(r"^sbatch (.*?)--export=(.*) (\S+\.sbatch)$", sl); assert m, sl[:200]
    pre, exp, script = m.group(1).split(), m.group(2), m.group(3); dep = [p for p in pre if p.startswith("--dependency=")]; rest = [p for p in pre if not p.startswith("--dependency=")]
    return rest, (dep[0].split("=", 1)[1] if dep else None), exp, script
plan = []
for j in ids:
    wd, sl = info[j]; rest, dep, exp, script = parse(sl); plan.append((j, wd, rest, dep, exp, script))
print("to move to the back:", len(plan)); new = {}
if DRY:
    for j, wd, rest, dep, exp, script in plan: print(j, [r for r in rest if r.startswith("--job-name")][0], "dep", dep, "| export", exp[:70], "|", script.split("/")[-1])
    sys.exit(0)
r = subprocess.run(["scancel"] + ids, capture_output=True, text=True, timeout=120); print("scancel rc", r.returncode, r.stderr[:200])
for j, wd, rest, dep, exp, script in plan:
    args = ["sbatch"] + rest
    if dep:
        kind, olds = dep.split(":", 1); keep = [new[o] for o in olds.split(":") if o in new]
        if keep: args.append(f"--dependency={kind}:" + ":".join(keep))
    args += ["--export=" + exp, script]
    r = subprocess.run(args, capture_output=True, text=True, cwd=wd, timeout=120)
    if r.returncode != 0: print("FAILED", j, r.stderr[:300]); continue
    new[j] = r.stdout.strip().split(";")[0]; print(j, "->", new[j], [a for a in args if a.startswith("--job-name")][0], [a for a in args if a.startswith("--dependency")])
json.dump(new, open("/scratch/js16012/tmp/bypass/requeue_dec1_map.json", "w"), indent=1); print("resubmitted", len(new), "of", len(plan))
