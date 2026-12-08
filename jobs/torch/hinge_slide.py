import json, math, os
S = os.environ["DECK"]
D = json.load(open('/scratch/js16012/tmp/bypass/hinge.json'))
E = ['ant', 'fourroom', 'pusht', 'cube']
NM = {'ant': 'AntMaze', 'fourroom': 'FourRoom', 'pusht': 'Push-T', 'cube': 'Cube'}
COL = {'ant': '#F2B544', 'fourroom': '#5FD4C4', 'pusht': '#8FB4E8', 'cube': '#7BD88F'}
SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'
KS = [1, 1.1, 1.25, 1.5, 2, 3, 4]
R = {e: [round(b / a, 2) for a, b in zip(D[e]['nores'], D[e]['res'])] for e in E}
W_, H_ = 1664, 450; L, Rm, T, B = 120, 250, 56, 84; pw, ph = W_ - L - Rm, H_ - T - B
X = lambda k: L + pw * math.log(k) / math.log(4)
Y = lambda v: T + ph * (1 - (v - 0.3) / 0.9)
o = [f'<rect x="{X(1.09):.0f}" y="{T}" width="{X(1.27) - X(1.09):.0f}" height="{ph}" fill="#F2B544" fill-opacity="0.13"/>',
     f'<text x="{(X(1.09) + X(1.27)) / 2:.0f}" y="{T - 14}" font-size="20" font-weight="600" fill="#F2B544" text-anchor="middle">the planner’s own push</text>']
for t in [0.4, 0.6, 0.8, 1.0]:
    dash = '' if t == 1.0 else ' stroke-dasharray="3 6"'
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{GREY if t == 1.0 else AX}" stroke-width="{2 if t == 1.0 else 1}"{dash}/>')
    o.append(f'<text x="{L - 12}" y="{Y(t) + 8:.0f}" font-size="24" fill="{GREY}" text-anchor="end">{t:.1f}</text>')
o.append(f'<text x="{X(2.6):.0f}" y="{Y(1.0) - 12:.0f}" font-size="21" fill="{GREY}">1.0: the residual changes nothing</text>')
for k in [1, 1.25, 1.5, 2, 3, 4]:
    o.append(f'<text x="{X(k):.0f}" y="{T + ph + 34}" font-size="24" fill="{GREY}" text-anchor="middle">{k:g}×</text><line x1="{X(k):.0f}" x2="{X(k):.0f}" y1="{T + ph}" y2="{T + ph + 8}" stroke="{GREY}" stroke-width="2"/>')
o.append(f'<text x="{L + pw / 2:.0f}" y="{H_ - 10}" font-size="24" fill="{SOFT}" text-anchor="middle">How far the action is pushed beyond a real one</text>')
ym = T + ph / 2
o.append(f'<text x="30" y="{ym:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 30 {ym:.0f})">Imagined move with the residual,</text>')
o.append(f'<text x="58" y="{ym:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 58 {ym:.0f})">over without it</text>')
ends = []
for e in E:
    pts = [(X(k), Y(v)) for k, v in zip(KS, R[e])]
    o.append('<polyline points="' + ' '.join(f'{x:.0f},{y:.0f}' for x, y in pts) + f'" fill="none" stroke="{COL[e]}" stroke-width="4"/>')
    o.append(''.join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{COL[e]}" stroke="#0F1B2D" stroke-width="2"/>' for x, y in pts))
    ends.append([pts[-1][1], e])
ends.sort()
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < 28: ends[i][0] = ends[i - 1][0] + 28
for y, e in ends:
    o.append(f'<text x="{L + pw + 18}" y="{y + 8:.0f}" font-size="24" font-weight="600" fill="{COL[e]}">{NM[e]} {R[e][-1]:.2f}</text>')
aria = ('Line chart of the imagined move with the residual over the imagined move without it, against how far the action is pushed, one line per environment. '
        + ' '.join(f"{NM[e]}: " + ', '.join(f"{v:.2f} at {k:g} times" for k, v in zip(KS, R[e])) + '.' for e in E)
        + ' All four lines stay near 1.0 for small pushes and fall for large ones. A band marks the planner’s own push, 1.09 to 1.27 times.')
svg = f'<svg role="img" aria-label="{aria}" width="{W_}" height="{H_}" viewBox="0 0 {W_} {H_}" font-family="Inter, Arial, sans-serif">' + ''.join(o) + '</svg>'
wr = D
html = f'''<section id="hinge" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">AFTER THE EVIDENCE · ARCHITECTURE IN PLACE OF A LOSS</p>
<h2>Does the residual act like a hinge loss with a margin?</h2>
<p class="ans">Yes. It leaves actions near the data alone and weakens those beyond a margin. No loss term is needed for that.</p>
{svg}
<p class="note">At a real action every line is at 1.0. Past a margin of 1.25 to 3 times the lines fall. The length loss acts the same way on reach: the first plan’s shortfall goes from 69% and 59% to 1% in navigation, and does not move in Push-T and Cube, where plans already reach. One limit: the planner’s own push lies inside the margin.</p>
<aside>Each line is the median imagined move of models with the residual predictor over that of the same models without it, both with variable lengths and the length loss, mean of 3 training seeds, on validation data. A real action is pushed k times further from the average action. Without the residual the imagined move at pushes of 1, 2 and 4 times is {D['ant']['nores'][0]}, {D['ant']['nores'][4]} and {D['ant']['nores'][6]} in AntMaze, {D['fourroom']['nores'][0]}, {D['fourroom']['nores'][4]} and {D['fourroom']['nores'][6]} in FourRoom, {D['pusht']['nores'][0]}, {D['pusht']['nores'][4]} and {D['pusht']['nores'][6]} in Push-T and {D['cube']['nores'][0]}, {D['cube']['nores'][4]} and {D['cube']['nores'][6]} in Cube; with it, {D['ant']['res'][0]}, {D['ant']['res'][4]} and {D['ant']['res'][6]}; {D['fourroom']['res'][0]}, {D['fourroom']['res'][4]} and {D['fourroom']['res'][6]}; {D['pusht']['res'][0]}, {D['pusht']['res'][4]} and {D['pusht']['res'][6]}; {D['cube']['res'][0]}, {D['cube']['res'][4]} and {D['cube']['res'][6]}. The same pattern on waypoints: with the real actions the residual does not improve the rollout, W goes from {D['ant']['w_real'][0]} to {D['ant']['w_real'][1]}, {D['fourroom']['w_real'][0]} to {D['fourroom']['w_real'][1]}, {D['pusht']['w_real'][0]} to {D['pusht']['w_real'][1]} and {D['cube']['w_real'][0]} to {D['cube']['w_real'][1]}; with the planner's own actions it improves, {D['ant']['w_plan'][0]} to {D['ant']['w_plan'][1]}, {D['fourroom']['w_plan'][0]} to {D['fourroom']['w_plan'][1]}, {D['pusht']['w_plan'][0]} to {D['pusht']['w_plan'][1]} and {D['cube']['w_plan'][0]} to {D['cube']['w_plan'][1]}. So the residual acts where the planner strays and not on real trips. The explicit penalty shown earlier has no margin: it pushes the imagined move to about 0.1 for every pushed action, and it hurts AntMaze and Cube. What is not established: that the hinge shape is why success rises. The planner's own actions are only 1.1 to 1.3 times as far from the average as real ones, inside the margin, and for an action anywhere in the planner's box the residual does not shrink the imagined move.</aside>
</section>
'''
open(f'{S}/slides/hinge.html', 'w').write(html)
d = json.load(open(f'{S}/deck.json')); o2 = [x for x in d['order'] if x != 'hinge']; o2.insert(o2.index('div5') + 1, 'hinge'); d['order'] = o2
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(R, o2[6:12], len(o2))
