import json, glob, os, collections
out=collections.defaultdict(list)
for f in sorted(glob.glob("/scratch/js16012/tmp/reach/oracle/*/p4*/reach_diag.jsonl")):
    key=f.split("/")[-3]; rows=[json.loads(l) for l in open(f)]
    first=[r for r in rows if r["steps_taken"]==0]; 
    steps=sorted(set(r["steps_taken"] for r in rows))
    if len(steps)<2: continue
    nxt=[r for r in rows if r["steps_taken"]==steps[1]]
    if not first or not nxt: continue
    import itertools
    a=[x for r in first for x in r["obs_goal_d2"]]; b=[x for r in nxt for x in r["obs_goal_d2"]]; n=min(len(a),len(b))
    reached=sum(1 for i in range(n) if b[i] < 0.25*a[i])/max(n,1); closer=sum(1 for i in range(n) if b[i] < a[i])/max(n,1)
    out[key].append((os.path.basename(os.path.dirname(f)), n, steps[:3], round(reached,2), round(closer,2)))
for k,v in out.items(): print(k, v)
