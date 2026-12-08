import json, os, re, math
S = os.environ["DECK"]
D = json.load(open('/scratch/js16012/tmp/bypass/hinge.json'))
E = ['ant', 'fourroom', 'pusht', 'cube']
NM = {'ant': 'AntMaze', 'fourroom': 'FourRoom', 'pusht': 'Push-T', 'cube': 'Cube'}
COL = {'ant': '#F2B544', 'fourroom': '#5FD4C4', 'pusht': '#8FB4E8', 'cube': '#7BD88F'}
KS = [1, 1.1, 1.25, 1.5, 2, 3, 4]
R = {e: [b / a for a, b in zip(D[e]['nores'], D[e]['res'])] for e in E}
GREY = '#93A6BC'; AX = '#5A6E88'; SOFT = '#C9D6E3'
W_, H_ = 480, 250; L, Rm, T, B = 56, 156, 14, 52; pw, ph = W_ - L - Rm, H_ - T - B
F = 'font-family="Inter, Arial, sans-serif"'

def frame(xt, yt, X, Y, xtitle, ytitle, xfmt, yfmt, zero=None):
    o = [f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T + ph}" stroke="{GREY}" stroke-width="2"/><line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="{GREY}" stroke-width="2"/>']
    for t in yt:
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{GREY if t == zero else AX}" stroke-width="1"' + ('' if t == zero else ' stroke-dasharray="3 6"') + '/>')
        o.append(f'<text x="{L - 8}" y="{Y(t) + 6:.0f}" font-size="18" fill="{GREY}" text-anchor="end">{yfmt(t)}</text>')
    for t in xt:
        o.append(f'<text x="{X(t):.0f}" y="{T + ph + 22}" font-size="18" fill="{GREY}" text-anchor="middle">{xfmt(t)}</text>')
    o.append(f'<text x="{L + pw / 2:.0f}" y="{H_ - 4}" font-size="18" fill="{SOFT}" text-anchor="middle">{xtitle}</text>')
    o.append(f'<text x="14" y="{T + ph / 2:.0f}" font-size="18" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 14 {T + ph / 2:.0f})">{ytitle}</text>')
    return o

def spread(items, gap=22):
    items = sorted(items)
    for i in range(1, len(items)):
        if items[i][0] - items[i - 1][0] < gap: items[i][0] = items[i - 1][0] + gap
    return items

# 1. residual: imagined move, with over without, against the push
X = lambda k: L + pw * math.log(k) / math.log(4); Y = lambda v: T + ph * (1 - (v - 0.3) / 0.85)
o = frame([1, 2, 4], [0.4, 0.7, 1.0], X, Y, 'push beyond a real action', 'move, with over without', lambda t: f'{t:g}×', lambda t: f'{t:.1f}', zero=1.0)
ends = []
for e in E:
    pts = [(X(k), Y(v)) for k, v in zip(KS, R[e])]
    o.append('<polyline points="' + ' '.join(f'{x:.0f},{y:.0f}' for x, y in pts) + f'" fill="none" stroke="{COL[e]}" stroke-width="3"/>')
    ends.append([pts[-1][1], e])
for y, e in spread(ends):
    o.append(f'<text x="{L + pw + 8}" y="{y + 6:.0f}" font-size="18" font-weight="600" fill="{COL[e]}">{NM[e]} {R[e][-1]:.2f}</text>')
a1 = 'Lines of the imagined move with the residual over without it against the push, one per environment. All start near 1.0 at a real action and fall for large pushes: ' + ', '.join(f'{NM[e]} {R[e][-1]:.2f}' for e in E) + ' at 4 times.'
g1 = f'<svg role="img" aria-label="{a1}" width="{W_}" height="{H_}" viewBox="0 0 {W_} {H_}" {F}>' + ''.join(o) + '</svg>'

def points(P, X, Y, xt, yt, xtitle, ytitle, xfmt, yfmt, aria):
    o = frame(xt, yt, X, Y, xtitle, ytitle, xfmt, yfmt, zero=0)
    labs = []
    for e, x, y, lab in P:
        o.append(f'<circle cx="{X(x):.0f}" cy="{Y(y):.0f}" r="9" fill="{COL[e]}" stroke="#0F1B2D" stroke-width="2"/>'); labs.append([Y(y), e, lab])
    for y, e, lab in spread(labs):
        o.append(f'<text x="{L + pw + 8}" y="{y + 6:.0f}" font-size="18" font-weight="600" fill="{COL[e]}">{NM[e]} {lab}</text>')
    return f'<svg role="img" aria-label="{aria}" width="{W_}" height="{H_}" viewBox="0 0 {W_} {H_}" {F}>' + ''.join(o) + '</svg>'

# 2. length loss: gain against the shortfall of the first plan
X2 = lambda v: L + pw * v / 75; Y2 = lambda v: T + ph * (1 - (v + 6) / 40)
g2 = points([('ant', 69, 29.1, '+29.1'), ('fourroom', 59, 18.7, '+18.7'), ('pusht', 5, -2.2, '−2.2'), ('cube', 1, 6.7, '+6.7')], X2, Y2, [0, 25, 50, 75], [0, 10, 20, 30],
            'first plan short of the goal', 'gain, points', lambda t: f'{t}%', lambda t: f'{t}',
            'Gain from the length loss against how far short of the goal the first plan stops at the fixed stride. Push-T 5 percent short, gain minus 2.2. Cube 1 percent, plus 6.7. FourRoom 59 percent, plus 18.7. AntMaze 69 percent, plus 29.1.')
# 3. frozen lower level: gain against how much joint training hurt the waypoints
X3 = lambda v: L + pw * v / 0.2; Y3 = lambda v: T + ph * (1 - (v + 6) / 24)
g3 = points([('pusht', 0.15, 12.6, '+12.6'), ('ant', 0.0, -0.9, '−0.9')], X3, Y3, [0, 0.1, 0.2], [0, 5, 10, 15],
            'W made worse by joint training', 'gain, points', lambda t: f'{t:g}', lambda t: f'{t}',
            'Gain from freezing the lower level against how much joint training worsened the waypoints. AntMaze: no worse, gain minus 0.9. Push-T: worse by 0.15, gain plus 12.6.')

CARD = 'flex:1; min-width:0; display:flex; flex-direction:column; gap:10px; padding:22px 26px; border-radius:16px; background:#16263F'
LAB = 'font-size:22px; font-weight:600; letter-spacing:3px; color:#F2B544'
H = 'font-size:27px; font-weight:600; line-height:1.2; color:#E8EEF4'
G = 'font-size:21px; line-height:1.3; color:#5FD4C4; font-weight:600'
old = open(f'{S}/slides/hinge3.html').read() if os.path.exists(f'{S}/slides/hinge3.html') else ''
m = re.search(r'<aside>(.*?)</aside>', old, re.S); aside = m.group(1) if m else ''
html = f'''<section id="hinge3" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p><p class="chip s1">1 training seed</p></div>
<p class="eyebrow">THE PROPOSAL · ARCHITECTURE IN PLACE OF A LOSS</p>
<h2>Does each change act like a hinge loss?</h2>
<p class="ans">Yes. Each one acts where its problem is, and does little where there is none.</p>
<div style="display:flex; flex-direction:row; gap:26px; align-items:stretch">
<div style="{CARD}">
<p style="{LAB}">RESIDUAL PREDICTOR</p>
<p style="{H}">Leaves real actions alone</p>
{g1}
<p style="{G}">Flat at 1.0 for a real action. It falls past a margin of 1.25 to 3 times.</p>
</div>
<div style="{CARD}">
<p style="{LAB}">LENGTH LOSS</p>
<p style="{H}">Helps where plans stop short</p>
{g2}
<p style="{G}">Little gain where plans already reach. Large gain where they stop short.</p>
</div>
<div style="{CARD}">
<p style="{LAB}">FROZEN LOWER LEVEL</p>
<p style="{H}">Helps where joint training hurt</p>
{g3}
<p style="{G}">Two environments only. FourRoom and Cube were not run.</p>
</div>
</div>
<p class="note">So no loss term is needed to get this shape. Two limits: the residual raises success in all four, not only where its problem is largest, and the planner’s own actions lie inside its margin.</p>
<aside>{aside}</aside>
</section>
'''
open(f'{S}/slides/hinge3.html', 'w').write(html)
d = json.load(open(f'{S}/deck.json')); o2 = [x for x in d['order'] if x != 'hinge3']; o2.insert(o2.index('evid') + 1, 'hinge3'); d['order'] = o2
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(o2[6:14], len(o2), 'aside', len(aside))
