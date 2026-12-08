# Dec 5: summary of the instrumented evaluation (HJEPA_WPLOG).  usage: wp_real.py TAG [peek]
import sys, os, json, glob, math, torch
H = '/scratch/js16012/hjepa_home/results'; TAG = sys.argv[1]; PEEK = len(sys.argv) > 2
ARMS = os.environ['WP_ARMS'].split() if os.environ.get('WP_ARMS') else ['l2o_fixed2', 'l2o_rand_uni', 'l2o_fact_fixed2_resid', 'l2o_fact_uni_resid']
ENVS = os.environ.get('WP_ENVS', 'fourroom cube pusht').split()
def n(x): return float(x.flatten().norm())
def task_stats(recs, succ, sts):
    recs = sorted(recs, key=lambda r: r['steps_taken'])
    if succ and sts == sts and sts is not None: recs = [r for r in recs if r['steps_taken'] <= sts]
    if len(recs) < 2: return None
    g = recs[0]['g']; g1 = recs[0]['g1']; D0 = n(recs[0]['o'] - g); D01 = n(recs[0]['o1'] - g1)
    pairs = [k for k in recs[0]['info'] if 'goal_' + k in recs[0]['info'] and recs[0]['info'][k].shape == recs[0]['info']['goal_' + k].shape and (k in ('xy', 'state', 'qpos') or 'block' in k or 'cube' in k) and all(k in r['info'] and 'goal_' + k in r['info'] for r in recs)]
    S0 = {k: n(recs[0]['info'][k] - recs[0]['info']['goal_' + k]) for k in pairs}
    out = {k: [] for k in ('ask_size', 'ask_prog', 'reach_left', 'real_prog', 'real_prog_l1', 'imag_left', 'seg_steps')}
    for k in pairs: out['real_prog_' + k] = []
    for a, b in zip(recs[:-1], recs[1:]):
        if 'w1' not in a: continue
        w = a['w1']; ask = n(w - a['o'])
        out['ask_size'].append(ask / max(D0, 1e-8)); out['ask_prog'].append((n(a['o'] - g) - n(w - g)) / max(D0, 1e-8))
        out['reach_left'].append(n(b['o'] - w) / max(ask, 1e-8)); out['real_prog'].append((n(a['o'] - g) - n(b['o'] - g)) / max(D0, 1e-8))
        out['real_prog_l1'].append((n(a['o1'] - g1) - n(b['o1'] - g1)) / max(D01, 1e-8)); out['imag_left'].append(n(a['wend'] - g) / max(n(a['o'] - g), 1e-8))
        out['seg_steps'].append(b['steps_taken'] - a['steps_taken'])
        for k in pairs:
            if S0[k] > 1e-8: out['real_prog_' + k].append((n(a['info'][k] - a['info']['goal_' + k]) - n(b['info'][k] - b['info']['goal_' + k])) / S0[k])
    if not out['ask_size']: return None
    med = lambda v: sorted(v)[len(v) // 2]
    r = {k: sum(v) / len(v) for k, v in out.items() if v}; r['reach_left_med'] = med(out['reach_left']); r['replans'] = len(out['ask_size']); r['first_ask_prog'] = out['ask_prog'][0]; r['first_real_prog'] = out['real_prog'][0]; r['first_reach_left'] = out['reach_left'][0]
    r['final_left'] = n(recs[-1]['o'] - g) / max(D0, 1e-8)
    r['first_imag_left'] = out['imag_left'][0]
    for k in pairs:
        if S0[k] > 1e-8: r['final_left_' + k] = n(recs[-1]['info'][k] - recs[-1]['info']['goal_' + k]) / S0[k]
    return r
res = {}
for env in ENVS:
    for arm in ARMS:
        for ts in ('', '_ts43', '_ts44'):
            d = f'{H}/{env}_{arm}{ts}_fd2/{TAG}/p42'; rows = []
            for f in sorted(glob.glob(d + '/wplog/tasks_*.pt')):
                c = d + '/chunks/' + os.path.basename(f).replace('.pt', '.json')
                if not os.path.exists(c): continue
                m = json.load(open(c)); recs = torch.load(f, weights_only=False)
                if PEEK:
                    r = recs[0]; print(env, arm, len(recs), 'calls; steps', [x['steps_taken'] for x in recs][:12], 'exec', r['exec_blocks'], 'n_actions', r['n_actions'], 'n_pred', r.get('n_pred'), 'top_h', r.get('top_horizon'))
                    print('  shapes', {k: tuple(v.shape) for k, v in r.items() if torch.is_tensor(v)}); print('  info', {k: tuple(v.shape) for k, v in r['info'].items()}); print('  chunk keys', {k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 80 else '...') for k, v in m.items()})
                succ = bool(m['episode_successes'][0]); sts = m.get('steps_to_success', [None])[0]
                t = task_stats(recs, succ, sts)
                if PEEK: print('  stats', t)
                if t: t['success'] = succ; rows.append(t)
            if rows: res[f'{env}_{arm}{ts}'] = rows
json.dump(res, open(f"/scratch/js16012/hjepa_home/results/diag/wp_real_{os.environ.get('WP_OUT', TAG)}.json", 'w'))
def agg(rows, key): v = [r[key] for r in rows if key in r and r[key] == r[key]]; return sum(v) / len(v) if v else float('nan')
for env in ENVS:
    keys = ['first_imag_left', 'ask_size', 'ask_prog', 'reach_left_med', 'real_prog', 'real_prog_l1', 'imag_left', 'replans', 'final_left', 'first_ask_prog', 'first_real_prog']
    extra = sorted({k for a in res if a.startswith(env) for r in res[a] for k in r if k.startswith('real_prog_') and k != 'real_prog_l1' or k.startswith('final_left_')})
    print(f'\n== {env}   columns: n_seeds n_tasks success | ' + ' '.join(keys + extra))
    for arm in ARMS:
        for split in ('all', 'solved', 'failed'):
            per = []
            for ts in ('', '_ts43', '_ts44'):
                rows = res.get(f'{env}_{arm}{ts}')
                if not rows: continue
                sel = [r for r in rows if split == 'all' or r['success'] == (split == 'solved')]
                if sel: per.append((len(sel), 100 * sum(r['success'] for r in rows) / len(rows), [agg(sel, k) for k in keys + extra]))
            if not per: continue
            m = [sum(p[2][i] for p in per if p[2][i] == p[2][i]) / max(1, sum(1 for p in per if p[2][i] == p[2][i])) for i in range(len(keys + extra))]
            print(f'{arm:24s} {split:6s} s{len(per)} n{sum(p[0] for p in per):3d} succ {sum(p[1] for p in per) / len(per):5.1f} | ' + ' '.join(f'{x:6.3f}' for x in m))

# paired by task (same start states): plain vs length loss, first top-level plan
import statistics as stt
for env in ENVS:
    for key in ('first_imag_left', 'imag_left', 'first_ask_prog', 'first_real_prog'):
        d = []; w = 0; sw = []
        for ts in ('', '_ts43', '_ts44'):
            A = res.get(f'{env}_l2o_fixed2{ts}'); B = res.get(f'{env}_l2o_rand_uni{ts}')
            if not A or not B or len(A) != len(B): continue
            for a, b in zip(A, B):
                if key in a and key in b: d.append(b[key] - a[key])
        if len(d) > 2:
            m = stt.mean(d); se = stt.stdev(d) / len(d) ** 0.5
            print(f'paired {env:8s} {key:16s} length - plain = {m:+.3f} (se {se:.3f}, n {len(d)}, length lower in {sum(x < 0 for x in d)} tasks)')
    for ts in ('', '_ts43', '_ts44'):
        A = res.get(f'{env}_l2o_fixed2{ts}')
        if not A: continue
        lo = [r['success'] for r in A if r['first_imag_left'] <= stt.median([x['first_imag_left'] for x in A])]; hi = [r['success'] for r in A if r['first_imag_left'] > stt.median([x['first_imag_left'] for x in A])]
        print(f'plain {env}{ts}: success when the first plan leaves less than the median {100*sum(lo)/len(lo):.0f}% (n {len(lo)}), more {100*sum(hi)/max(1,len(hi)):.0f}% (n {len(hi)})')
