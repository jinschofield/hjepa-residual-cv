import json, os
S = os.environ["DECK"]
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'; TEAL = '#5FD4C4'
E4 = ['AntMaze', 'FourRoom', 'Push-T', 'Cube']
W_, H_ = 490, 290; L, R, T, B = 44, 8, 26, 44; pw, ph = W_ - L - R, H_ - T - B
F = 'font-family="Inter, Arial, sans-serif"'

def chart(before, after, ymax, ticks, fmt, aria, tf=lambda t: f'{t:g}'):
    Y = lambda v: T + ph * (1 - v / ymax); o = []
    for t in ticks:
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{AX}" stroke-width="1" stroke-dasharray="3 6"/><text x="{L - 6}" y="{Y(t) + 6:.0f}" font-size="17" fill="{GREY}" text-anchor="end">{tf(t)}</text>')
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" stroke="{GREY}" stroke-width="2"/>')
    gw = pw / 4; bw = 42
    for i, e in enumerate(E4):
        cx = L + gw * i + gw / 2
        for j, (v, c) in enumerate([(before[i], GREY), (after[i], TEAL)]):
            x = cx - bw - 2 + j * (bw + 4)
            o.append(f'<rect x="{x:.0f}" y="{Y(v):.0f}" width="{bw}" height="{Y(0) - Y(v):.0f}" rx="4" fill="{c}"/><text x="{x + bw / 2:.0f}" y="{Y(v) - 6:.0f}" font-size="17" font-weight="600" fill="{INK}" text-anchor="middle">{fmt(v)}</text>')
        o.append(f'<text x="{cx:.0f}" y="{T + ph + 26}" font-size="19" fill="{SOFT}" text-anchor="middle">{e}</text>')
    return f'<svg role="img" aria-label="{aria}" width="{W_}" height="{H_}" viewBox="0 0 {W_} {H_}" {F}>' + ''.join(o) + '</svg>'

f2 = lambda v: f'{v:.2f}'
g1 = chart([0.77, 1.11, 0.43, 0.62], [0.68, 0.95, 0.30, 0.39], 1.3, [0.5, 1.0], f2,
           'Waypoints off the real path, W, without and with the residual. AntMaze 0.77 and 0.68. FourRoom 1.11 and 0.95. Push-T 0.43 and 0.30. Cube 0.62 and 0.39.')
g2 = chart([1.02, 1.23, 1.19, 1.04], [0.81, 0.51, 0.68, 0.78], 1.45, [0.5, 1.0], f2,
           'Imagined move for an action pushed 4 times beyond the data, O, without and with the residual. AntMaze 1.02 and 0.81. FourRoom 1.23 and 0.51. Push-T 1.19 and 0.68. Cube 1.04 and 0.78.')
pc = lambda v: f'{round(100 * v)}%'
g3 = chart([0.69, 0.59, 0.05, 0.01], [0.01, 0.01, 0.07, 0.00], 0.85, [0.25, 0.5, 0.75], pc,
           'Share of the way to the goal left by the first plan, at the fixed stride and with variable lengths and the length loss. AntMaze 69 percent and 1 percent. FourRoom 59 and 1. Push-T 5 and 7. Cube 1 and 0.', tf=pc)
CARD = 'flex:1; min-width:0; display:flex; flex-direction:column; gap:10px; padding:22px 26px; border-radius:16px; background:#16263F'
LAB = 'font-size:22px; font-weight:600; letter-spacing:3px; color:#F2B544'
H = 'font-size:26px; font-weight:600; line-height:1.2; color:#E8EEF4'
G = 'font-size:21px; line-height:1.3; color:#5FD4C4; font-weight:600'
leg = (f'<div style="display:flex; flex-direction:row; gap:44px; align-items:center; font-size:24px; color:{SOFT}">'
       f'<p><span style="display:inline-block; width:20px; height:20px; border-radius:4px; background:{GREY}; margin-right:10px"></span>Without the change</p>'
       f'<p><span style="display:inline-block; width:20px; height:20px; border-radius:4px; background:{TEAL}; margin-right:10px"></span>With the change</p></div>')
html = f'''<section id="ba" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">THE PROPOSAL · BEFORE AND AFTER</p>
<h2>Do the changes move these three values?</h2>
<p class="ans">Yes. The residual lowers both in all four. The length loss removes the shortfall in navigation.</p>
{leg}
<div style="display:flex; flex-direction:row; gap:26px; align-items:stretch">
<div style="{CARD}">
<p style="{LAB}">RESIDUAL PREDICTOR</p>
<p style="{H}">Short routes get closer to the data’s</p>
{g1}
<p style="{G}">W, waypoints off the real path. Lower is better.</p>
</div>
<div style="{CARD}">
<p style="{LAB}">RESIDUAL PREDICTOR</p>
<p style="{H}">Far actions lose power</p>
{g2}
<p style="{G}">O, imagined move for a far action. Lower is better.</p>
</div>
<div style="{CARD}">
<p style="{LAB}">LENGTH LOSS</p>
<p style="{H}">Plans leave less of the way uncovered</p>
{g3}
<p style="{G}">r, share of the way to the goal left by the first plan. Lower is better.</p>
</div>
</div>
<aside>Each pair is the same model without and with one change, mean of 3 training seeds unless stated, on held-out training data. Card 1: W at 4 steps with the planner's own search, without and with the residual predictor; in FourRoom both models have variable lengths with the length loss, in the other three both are at the fixed stride. Card 2: the median imagined move for a real action pushed 4 times further from the average action, in real moves, for models with variable lengths and the length loss, without and with the residual. The planner's own actions are only 1.1 to 1.3 times further out, and at that push the residual changes little. Card 3: r, the imagined distance from the end of the first plan to the goal over the distance from the start to the goal, median over the 50 evaluation tasks, at the first planning call. Grey: the fixed-stride model at training seed 42, one model. Teal: the mean of 3 models with variable lengths and the length loss. Both plan with the same number of actions of the same length. In Push-T and Cube the fixed-stride plan already reaches the goal, so there is nothing to remove. The earlier version of this card showed how often the length is read from the action: 0.43, 0.35, 0.40 and 0.46 without the length loss and 1.00, 1.00, 0.95 and 0.99 with it. These comparisons show that each change moves its value. They do not show that the moved value is why success rises.</aside>
</section>
'''
open(f'{S}/slides/ba.html', 'w').write(html)
d = json.load(open(f'{S}/deck.json')); o = [x for x in d['order'] if x != 'ba']; o.insert(o.index('fix') + 1, 'ba'); d['order'] = o
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print([(i + 1, x) for i, x in enumerate(o)][9:15], len(o))
