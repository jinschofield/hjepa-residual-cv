"""Trim spare training chunks: keep the first three queued chunks of every training, cancel the rest, and re-point every job that
waited on a cancelled chunk (the evaluations) at the last kept chunk.  Finished trainings took one or two chunks; preemption after
about two hours makes a single chunk unsafe, so three are kept."""
import subprocess, collections, sys, re
KEEP = 3; dry = "--dry" in sys.argv
rows = [l.split("|") for l in subprocess.run(["squeue", "-u", "js16012", "-h", "-o", "%i|%j|%T|%E"], capture_output=True, text=True).stdout.strip().split("\n") if l]
train = collections.defaultdict(list)
for jid, name, state, dep in rows:
    if re.match(r"^(ev_|clip_|diagev2_|oracle_|jointprec_|info_|diag_|graft_)", name): continue
    train[name].append(int(jid))
cancel, remap = [], {}
for name, ids in train.items():
    ids.sort()
    if len(ids) <= KEEP: continue
    keep, drop = ids[:KEEP], ids[KEEP:]; cancel += drop
    for d in drop: remap[d] = keep[-1]
updates = []
for jid, name, state, dep in rows:
    if int(jid) in remap or not dep or dep == "(null)": continue
    deps = [int(x) for x in re.findall(r"(\d+)", dep)]
    hit = [d for d in deps if d in remap]
    if hit: updates.append((jid, name, remap[hit[0]]))
print(f"trainings with spare chunks: {sum(1 for v in train.values() if len(v) > KEEP)}; chunks to cancel: {len(cancel)}; jobs to re-point: {len(updates)}")
if dry: sys.exit()
for jid, name, tgt in updates:
    r = subprocess.run(["scontrol", "update", f"jobid={jid}", f"dependency=afterok:{tgt}"], capture_output=True, text=True)
    if r.returncode: print("update failed", jid, name, r.stderr.strip()[:120])
for i in range(0, len(cancel), 40): subprocess.run(["scancel"] + [str(x) for x in cancel[i:i + 40]])
print("done")
