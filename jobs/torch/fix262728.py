import json, os, re
S = os.environ["DECK"]
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'; TEAL = '#5FD4C4'; AMB = '#F2B544'
E4 = ['AntMaze', 'FourRoom', 'Push-T', 'Cube']

# ---------- slide 26: what the residual does to unrealistic actions (the curve)
h = open(f'{S}/slides/hinge.html').read()
svg = re.search(r'<svg role="img".*?</svg>', h, re.S).group(0)
ha = re.search(r'<aside>(.*?)</aside>', h, re.S).group(1)
act = f'''<section id="act" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">UNREALISTIC ACTIONS · THE FIX</p>
<h2>What does the residual do to unrealistic actions?</h2>
<p class="ans">It weakens actions far outside the data. It leaves real actions, and the planner’s own, alone.</p>
{svg}
<p class="note">Read left to right: at a real action (1×) every line is at 1.0, so the residual changes nothing. The further an action is pushed beyond the data, the more the residual shrinks what the model imagines it does.</p>
<aside>{ha}</aside>
</section>
'''
open(f'{S}/slides/act.html', 'w').write(act)

# ---------- slide 27: where is each failure a problem (tiles)
def tile(v, note=''):
    c, lab = (TEAL, 'A problem') if v >= 70 else ((AMB, 'Weaker') if v >= 60 else (GREY, 'Not a problem'))
    return (f'<div style="flex:1; min-width:0; display:flex; flex-direction:column; gap:4px; padding:18px 22px; border-radius:14px; background:#16263F; border-left:8px solid {c}">'
            f'<p style="font-family:\'Space Grotesk\', Arial, sans-serif; font-size:48px; font-weight:600; line-height:1; color:{c}">{v}%</p>'
            f'<p style="font-size:22px; font-weight:600; color:{INK}">{lab}</p></div>')
def row(label, sub, vals):
    return (f'<div style="display:flex; flex-direction:row; gap:20px; align-items:stretch"><div style="width:400px; flex:none; display:flex; flex-direction:column; justify-content:center; gap:4px">'
            f'<p style="font-size:28px; font-weight:600; color:{INK}">{label}</p><p style="font-size:21px; line-height:1.3; color:{SOFT}">{sub}</p></div>' + ''.join(tile(v) for v in vals) + '</div>')
headrow = ('<div style="display:flex; flex-direction:row; gap:20px"><div style="width:400px; flex:none"></div>'
           + ''.join(f'<p style="flex:1; min-width:0; font-size:24px; font-weight:600; color:{GREY}; padding-left:22px">{e}</p>' for e in E4) + '</div>')
fronts = f'''<section id="fronts" class="dense">
<div class="seedkey"><p class="chip sm">37 logged models</p></div>
<p class="eyebrow">UNREALISTIC WAYPOINTS AND ACTIONS · WHERE EACH MATTERS</p>
<h2>Where is each failure a problem?</h2>
<p class="ans">Unrealistic waypoints matter in all four, least in Cube. Unrealistic actions matter in navigation only.</p>
<div style="display:flex; flex-direction:column; gap:20px">
{headrow}
{row('Unrealistic waypoints', 'How often a failed task misses its waypoints more than a solved task', [89, 71, 83, 62])}
{row('Unrealistic actions', 'How often a failed task uses actions further from the data', [92, 89, 56, 52])}
</div>
<p class="note">Each number compares the failed and the solved tasks of the same model. 50% means no link. At 70% or more I call it a problem. Cube’s waypoints are at 62% across tasks, and across models they explain half of success.</p>
<aside>Both rows compare the failed and the solved tasks of the same model on the evaluation tasks, over the 9, 7, 12 and 9 logged models in AntMaze, FourRoom, Push-T and Cube, each measure standardised within its model. Row 1: after the agent acts, the share of the way to the first imagined waypoint that is still left, median per task. Row 2: the distance from the planner's chosen actions to their nearest training action, mean per task. A hard task could cause both the measure and the failure, so the numbers show that they go together. Cube, row 1: across its 70 models the waypoint measure W explains 0.49 of success with each model family held out, so I count it as a problem there too. The earlier version of this slide showed success explained across models; that view is in the appendix slides on each part.</aside>
</section>
'''
open(f'{S}/slides/fronts.html', 'w').write(fronts)

# ---------- slide 28: summary, paired bars of success without and with the residual
W, H = 1664, 440; L, R, T, B = 110, 30, 50, 70; pw, ph = W - L - R, H - T - B
Y = lambda v: T + ph * (1 - v / 110)
o = []
for t in [25, 50, 75, 100]:
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{AX}" stroke-width="1" stroke-dasharray="3 6"/><text x="{L - 12}" y="{Y(t) + 8:.0f}" font-size="24" fill="{GREY}" text-anchor="end">{t}</text>')
o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" stroke="{GREY}" stroke-width="2"/>')
o.append(f'<text x="30" y="{T + ph / 2:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 30 {T + ph / 2:.0f})">Tasks solved (%)</text>')
o.append(f'<rect x="{L}" y="6" width="22" height="22" rx="4" fill="{GREY}"/><text x="{L + 32}" y="25" font-size="24" fill="{SOFT}">Without the residual</text><rect x="{L + 320}" y="6" width="22" height="22" rx="4" fill="{TEAL}"/><text x="{L + 352}" y="25" font-size="24" fill="{SOFT}">With the residual</text>')
gw = pw / 4; bw = 130
for i, (e, a, b, g) in enumerate([('AntMaze', 35.1, 49.1, '+14.0'), ('FourRoom', 88.7, 100, '+11.3'), ('Push-T', 39.3, 47.6, '+8.3'), ('Cube', 43.1, 56.0, '+12.9')]):
    cx = L + gw * i + gw / 2
    for j, (v, c) in enumerate([(a, GREY), (b, TEAL)]):
        x = cx - bw - 3 + j * (bw + 6)
        o.append(f'<rect x="{x:.0f}" y="{Y(v):.0f}" width="{bw}" height="{Y(0) - Y(v):.0f}" rx="5" fill="{c}"/><text x="{x + bw / 2:.0f}" y="{Y(v) - 8:.0f}" font-size="24" font-weight="600" fill="{INK}" text-anchor="middle">{v:.1f}</text>')
    o.append(f'<text x="{cx:.0f}" y="{T + ph + 34}" font-size="24" fill="{SOFT}" text-anchor="middle">{e}</text><text x="{cx:.0f}" y="{T + ph + 64}" font-size="24" font-weight="700" fill="{TEAL}" text-anchor="middle">{g} points</text>')
bars = (f'<svg role="img" aria-label="Paired bars of tasks solved without and with the residual. AntMaze 35.1 and 49.1. FourRoom 88.7 and 100. Push-T 39.3 and 47.6. Cube 43.1 and 56.0." '
        f'width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, Arial, sans-serif">' + ''.join(o) + '</svg>')
old = open(f'{S}/slides/sum2.html').read(); sa = re.search(r'<aside>(.*?)</aside>', old, re.S).group(1)
sum2 = f'''<section id="sum2" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">UNREALISTIC ACTIONS · SUMMARY</p>
<h2>Does the residual fix it?</h2>
<p class="ans">Success rises in all four. The planner still picks unrealistic actions; the residual stops the far ones from paying off.</p>
{bars}
<p class="note">The gain is an ablation, so the residual is the cause. How much of it comes from weakening far actions, and how much from more realistic waypoints, is not yet separated.</p>
<aside>Tasks solved, mean of 3 training seeds by 3 planner seeds, the same model without and with the residual predictor. In FourRoom both models have variable lengths with the length loss; the other three pairs are at the fixed stride. {sa}</aside>
</section>
'''
open(f'{S}/slides/sum2.html', 'w').write(sum2)
d = json.load(open(f'{S}/deck.json')); d['order'] = [x for x in d['order'] if x != 'hinge']
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(len(d['order']), [(i + 1, x) for i, x in enumerate(d['order'])][24:29])
