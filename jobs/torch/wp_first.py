# Dec 5: first-plan arrival per training seed from the instrumented logs (HJEPA_WPLOG).  usage: wp_first.py
import os, json, glob, torch, statistics as S
H = '/scratch/js16012/hjepa_home/results'
ARMS = ['l2o_fixed2', 'l2o_rand_uni', 'l2o_fact_fixed2_resid', 'l2o_fact_uni_resid']
def n(x): return float(x.flatten().norm())
def q(r):
    D = max(n(r['o'] - r['g']), 1e-8)
    return dict(end_left=n(r['wend'] - r['g']) / D, end_move=n(r['wend'] - r['o']) / D, w1_move=n(r['w1'] - r['o']) / D, w1_left=n(r['w1'] - r['g']) / D)
res = {}
for tag in ('wp', 'wp_c3'):
    for env in ('fourroom', 'cube', 'pusht'):
        for arm in ARMS:
            for ts in ('', '_ts43', '_ts44'):
                d = f'{H}/{env}_{arm}{ts}_fd2/{tag}/p42'; rows = []
                for f in sorted(glob.glob(d + '/wplog/tasks_*.pt')):
                    c = d + '/chunks/' + os.path.basename(f).replace('.pt', '.json')
                    if not os.path.exists(c): continue
                    m = json.load(open(c)); succ = bool(m['episode_successes'][0]); sts = m.get('steps_to_success', [None])[0]
                    recs = sorted(torch.load(f, weights_only=False), key=lambda r: r['steps_taken'])
                    if succ and sts is not None and sts == sts: recs = [r for r in recs if r['steps_taken'] <= sts]
                    recs = [r for r in recs if 'wend' in r and 'w1' in r]
                    if not recs: continue
                    a = q(recs[0]); allq = [q(r) for r in recs]
                    rows.append(dict(success=succ, first=a, mean={k: sum(x[k] for x in allq) / len(allq) for k in a}, calls=len(recs)))
                if rows: res[f'{tag}/{env}_{arm}{ts}'] = rows
json.dump(res, open(f'{H}/diag/wp_first.json', 'w'))
med = lambda v: S.median(v) if v else float('nan')
for k, rows in res.items():
    f = lambda key, sel=None: med([r['first'][key] for r in rows if sel is None or r['success'] == sel])
    succ = 100 * sum(r['success'] for r in rows) / len(rows)
    print(f"{k:42s} n{len(rows):3d} succ {succ:5.1f} | first plan med: end_left {f('end_left'):.2f} end_move {f('end_move'):.2f} w1_move {f('w1_move'):.2f} w1_left {f('w1_left'):.2f} | end_left solved {f('end_left', True):.2f} failed {f('end_left', False):.2f} | share>0.5 {sum(r['first']['end_left'] > .5 for r in rows) / len(rows):.2f} | all-replan end_left med {med([r['mean']['end_left'] for r in rows]):.2f} end_move {med([r['mean']['end_move'] for r in rows]):.2f}")
