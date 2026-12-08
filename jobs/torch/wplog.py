import re,sys,collections
for f in sys.argv[1:]:
    D=collections.defaultdict(list)
    for ln in open(f,errors='ignore').read().replace('\r','\n').split('\n'):
        m=re.match(r'\[(\S+)\] \[Epoch (\d+)/5\] step (\d+)/\d+ pred ([\d.]+) sigreg ([\d.]+).* wp ([\d.eE+-]+) wp_off ([\d.eE+-]+) wp_cost ([\d.eE+-]+)',ln)
        if m: D[m.group(1)].append((int(m.group(2)),int(m.group(3)),float(m.group(4)),float(m.group(6)),float(m.group(7)),float(m.group(8))))
    print('==',f)
    for a,r in sorted(D.items()):
        print(a,'lines',len(r))
        eps=sorted(set(x[0] for x in r))
        for e in eps:
            v=[x for x in r if x[0]==e]; 
            for nm,part in [('first 10',v[:10]),('last 10',v[-10:])]:
                import statistics as st
                print(f"   epoch {e} {nm:8s} step {part[0][1]:>6}-{part[-1][1]:<6} pred {st.mean(x[2] for x in part):.4f}  wp {st.mean(x[3] for x in part):.4f}  wp_off {st.mean(x[4] for x in part):.4f}  wp_cost {st.mean(x[5] for x in part):.4f}")
