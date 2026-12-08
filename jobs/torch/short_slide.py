import json, os
S = os.environ["DECK"]
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'; TEAL = '#5FD4C4'; RED = '#E88F8F'
DATA = [('AntMaze', 69, 1, True), ('FourRoom', 59, 1, True), ('Push-T', 5, 7, False), ('Cube', 1, 0, False)]
W, H = 1664, 470; L, R, T, B = 110, 30, 56, 96; pw, ph = W - L - R, H - T - B
Y = lambda v: T + ph * (1 - v / 80)
o = []
for t in [20, 40, 60, 80]:
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{AX}" stroke-width="1" stroke-dasharray="3 6"/><text x="{L - 12}" y="{Y(t) + 8:.0f}" font-size="24" fill="{GREY}" text-anchor="end">{t}%</text>')
o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" stroke="{GREY}" stroke-width="2"/>')
o.append(f'<text x="30" y="{T + ph / 2:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 30 {T + ph / 2:.0f})">Distance to goal left by the first plan</text>')
o.append(f'<rect x="{L}" y="6" width="22" height="22" rx="4" fill="{GREY}"/><text x="{L + 32}" y="25" font-size="24" fill="{SOFT}">Fixed stride (red: problem area)</text>'
         f'<rect x="{L + 470}" y="6" width="22" height="22" rx="4" fill="{TEAL}"/><text x="{L + 502}" y="25" font-size="24" fill="{SOFT}">Variable lengths with the length loss</text>')
gw = pw / 4; bw = 130
for i, (e, a, b, prob) in enumerate(DATA):
    cx = L + gw * i + gw / 2
    for j, (v, c) in enumerate([(a, RED if prob else GREY), (b, TEAL)]):
        x = cx - bw - 3 + j * (bw + 6); h = max(3, Y(0) - Y(v))
        o.append(f'<rect x="{x:.0f}" y="{Y(0) - h:.0f}" width="{bw}" height="{h:.0f}" rx="5" fill="{c}"/><text x="{x + bw / 2:.0f}" y="{Y(0) - h - 10:.0f}" font-size="28" font-weight="700" fill="{INK}" text-anchor="middle">{v}%</text>')
    o.append(f'<text x="{cx:.0f}" y="{T + ph + 36}" font-size="26" font-weight="600" fill="{INK}" text-anchor="middle">{e}</text>')
    o.append(f'<text x="{cx:.0f}" y="{T + ph + 70}" font-size="22" font-weight="600" fill="{RED if prob else GREY}" text-anchor="middle">{"Problem area" if prob else "Already reaches the goal"}</text>')
aria = 'Paired bars of the share of the distance to the goal that the first plan leaves uncovered, fixed stride against variable lengths with the length loss. ' + ' '.join(f'{e}: {a} percent and {b} percent.' for e, a, b, _ in DATA) + ' AntMaze and FourRoom are the problem areas.'
svg = f'<svg role="img" aria-label="{aria}" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, Arial, sans-serif">' + ''.join(o) + '</svg>'
html = f'''<section id="short" class="dense">
<div class="seedkey"><p class="chip sm">H-JEPA, on the evaluation tasks</p></div>
<p class="eyebrow">GENERALIZATION · THE FIX</p>
<h2>Does the plan still stop short?</h2>
<p class="ans">No. In navigation the first plan went from 69% and 59% short of the goal to 1% short.</p>
{svg}
<p class="note">This is the planner’s imagination at the first plan: 0% means the imagined plan ends at the goal. Both models plan with the same number of actions of the same length, so the extra reach is in the model. The new model has variable lengths and the length loss together; which of the two does it is not separated yet.</p>
<aside>The measure is r: the imagined distance from the end of the first plan to the goal, over the distance from the start to the goal, median over the 50 evaluation tasks. Red and grey bars: the fixed-stride model at training seed 42, one model. Teal bars: the mean of 3 models with variable lengths and the length loss. Red marks the problem areas, where the fixed-stride plan stops far short. In Push-T and Cube the fixed-stride plan already reaches the goal, so there is nothing to fix, and the change from 5 to 7 percent in Push-T is inside the noise. Tasks solved for the same comparison, mean of 3 training seeds by 3 planner seeds: 35.1 to 64.2, 70.0 to 88.7, 39.3 to 37.1 and 43.1 to 49.8. Open: models with variable lengths and no length loss are not yet logged on the tasks. If their plans also reach the goal, training on variable lengths explains the fix and the length loss does not; the AntMaze job that decides this is queued. The plan's size is the same for both models: the first plan has 9 top-level actions in AntMaze, 12 in FourRoom, 8 in Push-T and 2 in Cube, and at evaluation every action is set to 2 lower-level steps. So the fixed-stride model's shortfall is not a shorter plan; for the same plan size it imagines covering less ground.</aside>
</section>
'''
open(f'{S}/slides/short.html', 'w').write(html)
d = json.load(open(f'{S}/deck.json')); o2 = [x for x in d['order'] if x != 'short']; o2.insert(o2.index('shift') + 1, 'short'); d['order'] = o2
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print([(i + 1, x) for i, x in enumerate(o2)][30:38], len(o2))
