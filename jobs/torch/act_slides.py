import json, re, math, os
S = os.environ["DECK"]
D = json.load(open('/scratch/js16012/tmp/bypass/act_build.json'))
E = ['ant', 'fourroom', 'pusht', 'cube']
NM = {'ant': 'AntMaze', 'fourroom': 'FourRoom', 'pusht': 'Push-T', 'cube': 'Cube'}
SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'
COL = {'ant': '#F2B544', 'fourroom': '#5FD4C4', 'pusht': '#8FB4E8', 'cube': '#7BD88F'}
NTOT = sum(D[e]['n'] for e in E)
sg = lambda v: ('+' if v > 0 else '−') + f'{abs(v):.2f}'

def row(lab, vals, cls=''):
    return f'<tr><td>{lab}</td>' + ''.join(f'<td class="n {cls}">{v}</td>' for v in vals) + '</tr>'

# ---- slide A: what the planner's actions look like
tabA = '<table class="t sm"><tr class="h"><th style="width:52%"></th>' + ''.join(f'<th class="n">{NM[e]}</th>' for e in E) + '</tr>'
tabA += row('Distance to the nearest training action (a real action is 1×)', ['26×', '24×', '20×', '17×'], 'bad')
tabA += row('Size, against a real action', ['1.27×', '1.09×', '1.13×', '1.23×'])
tabA += row('Coordinates at the edge of the range: planner’s actions', ['50%', '44%', '46%', '50%'], 'bad')
tabA += row('Coordinates at the edge of the range: real actions', [f"{round(100 * D[e]['real_sat'])}%" for e in E])
tabA += row('Imagined move for an action anywhere in the range (real moves)', [f"{D[e]['box']['p'][1]:.2f}" for e in E])
tabA += row('Models differ in that move by', [f"{D[e]['box']['differ']:.2f}×" for e in E]) + '</table>'
A = f'''<section id="actwhere" class="dense">
<div class="seedkey"><p class="chip sm">{NTOT} models</p></div>
<p class="eyebrow">UNREALISTIC ACTIONS · WHERE IT IS A PROBLEM</p>
<h2>What do the planner’s actions look like?</h2>
<p class="ans">They are not much larger than real actions. They sit at the edges of the range, in combinations the data does not have.</p>
{tabA}
<div class="spacer"></div>
<p class="note">The planner searches inside a box that holds 96% of each action coordinate. So it cannot pick an action 4 times too large, which is what I measured before. The last two rows use an action drawn anywhere in that box.</p>
<aside>Rows 1 to 3 are for H-JEPA's fixed-stride model on the evaluation tasks, training seed 42, medians over plans. Row 2 is the mean distance of the chosen actions from the average training action, in units of the actions' spread, 1.22, 1.07, 1.05 and 1.08, over the same for real actions, 0.96, 0.98, 0.93 and 0.88. Row 3 is the share of a chosen action's coordinates within 5 percent of the edge of the search box. Rows 4 to 6 are measured on validation data for every model with success of at least 15: {D['ant']['n']}, {D['fourroom']['n']}, {D['pusht']['n']} and {D['cube']['n']}. The box is the 2nd to 98th percentile of each coordinate of the real actions. Row 5 is the median, over models, of the median imagined move for an action drawn uniformly in the box, in units of a real move. Row 6 is the 90th over the 10th percentile of that across models. AntMaze coverage when this slide was made: {D['ant']['total']} of 92 models measured.</aside>
</section>
'''
open(f'{S}/slides/actwhere.html', 'w').write(A)

# ---- slide B: rank correlation against push size
W_, H_ = 1664, 470; L, R, T, B = 120, 250, 56, 84; pw, ph = W_ - L - R, H_ - T - B
KS = [1, 1.25, 1.5, 2, 3, 4]
X = lambda k: L + pw * math.log(k) / math.log(4)
Y = lambda v: T + ph * (1 - (v + 0.5) / 1.3)
o = [f'<rect x="{X(1.09):.0f}" y="{T}" width="{X(1.27) - X(1.09):.0f}" height="{ph}" fill="#F2B544" fill-opacity="0.13"/>',
     f'<text x="{(X(1.09) + X(1.27)) / 2:.0f}" y="{T - 14}" font-size="20" font-weight="600" fill="#F2B544" text-anchor="middle">the planner’s own push</text>']
for t in [-0.4, -0.2, 0, 0.2, 0.4, 0.6]:
    dash = '' if t == 0 else ' stroke-dasharray="3 6"'
    lab = ('+' if t > 0 else ('−' if t < 0 else '')) + f'{abs(t):.1f}'
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{GREY if t == 0 else AX}" stroke-width="{2 if t == 0 else 1}"{dash}/>')
    o.append(f'<text x="{L - 12}" y="{Y(t) + 8:.0f}" font-size="24" fill="{GREY}" text-anchor="end">{lab}</text>')
for k in KS:
    o.append(f'<text x="{X(k):.0f}" y="{T + ph + 34}" font-size="24" fill="{GREY}" text-anchor="middle">{k:g}×</text><line x1="{X(k):.0f}" x2="{X(k):.0f}" y1="{T + ph}" y2="{T + ph + 8}" stroke="{GREY}" stroke-width="2"/>')
o.append(f'<text x="{L + pw / 2:.0f}" y="{H_ - 10}" font-size="24" fill="{SOFT}" text-anchor="middle">How far the action is pushed beyond a real one</text>')
ym = T + ph / 2
o.append(f'<text x="30" y="{ym:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 30 {ym:.0f})">Rank correlation of the imagined</text>')
o.append(f'<text x="58" y="{ym:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 58 {ym:.0f})">move with success</text>')
ends = []
for e in E:
    pts = [(X(k), Y(v)) for k, v in zip(KS, D[e]['rho'])]
    o.append('<polyline points="' + ' '.join(f'{x:.0f},{y:.0f}' for x, y in pts) + f'" fill="none" stroke="{COL[e]}" stroke-width="4"/>')
    o.append(''.join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{COL[e]}" stroke="#0F1B2D" stroke-width="2"/>' for x, y in pts))
    ends.append([pts[-1][1], e])
ends.sort()
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < 28: ends[i][0] = ends[i - 1][0] + 28
for y, e in ends:
    o.append(f'<text x="{L + pw + 18}" y="{y + 8:.0f}" font-size="24" font-weight="600" fill="{COL[e]}">{NM[e]} {sg(D[e]["rho"][-1])}</text>')
o.append(f'<text x="{X(2.2):.0f}" y="{Y(0.52):.0f}" font-size="21" fill="{GREY}">above 0: a larger imagined move goes with success</text>')
o.append(f'<text x="{X(1.02):.0f}" y="{Y(-0.42):.0f}" font-size="21" fill="{GREY}">below 0: a smaller imagined move goes with success</text>')
aria = ('Line chart of the rank correlation between the imagined move for a pushed action and success, against the push size, one line per environment. '
        + ' '.join(f"{NM[e]}: " + ', '.join(f"{v:+.2f} at {k:g} times" for k, v in zip(KS, D[e]['rho'])) + '.' for e in E)
        + ' A band marks the planner’s own push, 1.09 to 1.27 times.')
svg = f'<svg role="img" aria-label="{aria}" width="{W_}" height="{H_}" viewBox="0 0 {W_} {H_}" font-family="Inter, Arial, sans-serif">' + ''.join(o) + '</svg>'
lo = [D[e]['box']['lofo'] for e in E]
Bh = f'''<section id="actexp" class="dense">
<div class="seedkey"><p class="chip sm">{NTOT} models</p></div>
<p class="eyebrow">UNREALISTIC ACTIONS · DOES IT EXPLAIN SUCCESS</p>
<h2>Does the model’s response to such actions explain success?</h2>
<p class="ans">Not as I assumed. At the planner’s own push, a larger imagined move goes with success in navigation.</p>
{svg}
<p class="note">I had used a push of 4 times, chosen without a reason. There a smaller move goes weakly with success in all four. At the pushes the planner can make, the sign in AntMaze and FourRoom is the opposite. For an action anywhere in the box the imagined move explains {sg(lo[0])} and {sg(lo[1])} of success there, against {sg(lo[2])} and {sg(lo[3])} in Push-T and Cube.</p>
<aside>Each point is the Spearman rank correlation, across the models of one environment, between success and the median imagined move for real actions pushed k times further from the average action. The models are those with success of at least 15: {D['ant']['n']}, {D['fourroom']['n']}, {D['pusht']['n']} and {D['cube']['n']}. The band is the push the planner makes on the evaluation tasks: 1.27, 1.09, 1.13 and 1.23 times. Success explained is from a line fitted with all seeds of a model held out together. For an action drawn anywhere in the planner's box: rank correlation {D['ant']['box']['rho']:+.2f}, {D['fourroom']['box']['rho']:+.2f}, {D['pusht']['box']['rho']:+.2f} and {D['cube']['box']['rho']:+.2f}; success explained {lo[0]:+.2f}, {lo[1]:+.2f}, {lo[2]:+.2f} and {lo[3]:+.2f}. For a real action with half its coordinates moved to the edge of the box: rank correlation {D['ant']['sat0.5']['rho']:+.2f}, {D['fourroom']['sat0.5']['rho']:+.2f}, {D['pusht']['sat0.5']['rho']:+.2f} and {D['cube']['sat0.5']['rho']:+.2f}; success explained {D['ant']['sat0.5']['lofo']:+.2f}, {D['fourroom']['sat0.5']['lofo']:+.2f}, {D['pusht']['sat0.5']['lofo']:+.2f} and {D['cube']['sat0.5']['lofo']:+.2f}. At a push of 4 times success explained is {D['ant']['k4']['lofo']:+.2f}, {D['fourroom']['k4']['lofo']:+.2f}, {D['pusht']['k4']['lofo']:+.2f} and {D['cube']['k4']['lofo']:+.2f}. Reading: in navigation the tasks need large moves, and models that imagine larger moves for the actions the planner can pick do better; this fits the penalty result, where forcing a small move hurt AntMaze. AntMaze coverage when this slide was made: {D['ant']['total']} of 92 models measured.</aside>
</section>
'''
open(f'{S}/slides/actexp.html', 'w').write(Bh)

# ---- act slide: the residual only at extreme pushes
s = open(f'{S}/slides/act.html').read()
m = re.search(r'<p class="ans">.*?</p>', s, re.S)
s = s[:m.start()] + '<p class="ans">Only for pushes far beyond the planner’s range. Inside that range it changes little.</p>' + s[m.end():]
m = re.search(r'<p class="note"( style="[^"]*")?>.*?</p>', s, re.S)
bx = lambda e: f"{D[e]['nores']['box']:.2f} to {D[e]['res']['box']:.2f}"
s = s[:m.start()] + f'<p class="note"{m.group(1) or ""}>The figure is at a push of 4 times, where the residual lowers the imagined move in all four. For an action anywhere in the planner’s box it does not: {bx("ant")}, {bx("fourroom")}, {bx("pusht")} and {bx("cube")}.</p>' + s[m.end():]
open(f'{S}/slides/act.html', 'w').write(s)
for f, e in [('offdata', 'APPENDIX · UNREALISTIC ACTIONS · AT A PUSH OF 4'), ('fronts', 'APPENDIX · EACH MEASURE ON ITS OWN')]:
    t = open(f'{S}/slides/{f}.html').read(); m = re.search(r'<p class="eyebrow">.*?</p>', t)
    open(f'{S}/slides/{f}.html', 'w').write(t[:m.start()] + f'<p class="eyebrow">{e}</p>' + t[m.end():])
t = open(f'{S}/slides/evid.html').read(); a = 'OOD actions lose 20% to 58% of their power.'
if a in t: open(f'{S}/slides/evid.html', 'w').write(t.replace(a, 'Actions pushed far beyond the data lose 20% to 58% of their power.'))

if '<table class="t sm">' in open(f'{S}/slides/where.html').read():
    # ---- slide 14 (where): bars instead of a table ; slide 15 (flat): chart with the fit line
    s = open(f'{S}/slides/where.html').read(); i = s.index('<table class="t sm">'); j = s.index('</table>') + len('</table>')
    img = '<img src="/_blob/f630d7d8ffe2932edb2de21e6075aef6" alt="Bars of how much further off the real path the least realistic tenth of models is than the most realistic tenth. Ordinary trips: AntMaze 27 percent, FourRoom 20, Push-T 31, Cube 94. Long trips: AntMaze 110 percent, FourRoom 25, Push-T 58, Cube 75." style="display:block; width:1664px; height:500px">'
    s = s[:i] + img + s[j:]
    s = s.replace('<div class="spacer"></div>\n', '')
    m = re.search(r'<p class="note">.*?</p>', s, re.S)
    s = s[:m.start()] + '<p class="note">Each bar is how much further off the real path the least realistic tenth of models is than the most realistic tenth. A short bar means the models are alike there, so realism cannot tell them apart. Plans are unrealistic everywhere; what differs is whether models differ.</p>' + s[m.end():]
    s = s.replace('<aside>', '<aside>The values behind the bars, as W of the most to the least realistic tenth of models. Ordinary trips: AntMaze 0.68 to 0.87, FourRoom 1.03 to 1.24, Push-T 0.37 to 0.48, Cube 0.39 to 0.76. Long trips: 0.44 to 0.92, 0.55 to 0.69, 0.28 to 0.44 and 0.37 to 0.65. ', 1)
    open(f'{S}/slides/where.html', 'w').write(s)
    s = open(f'{S}/slides/flat.html').read()
    m = re.search(r'<img src="/_blob/ee1cc8e0032653f9951d92c446706dcd" alt="([^"]*)"', s)
    if m: s = s[:m.start()] + '<img src="/_blob/5a7824ad3d28e3cb8e68dc78208cba31" alt="' + m.group(1) + ' A dashed fit line rises through the points; R squared is 0.73 over the 8 cases."' + s[m.end():]
    open(f'{S}/slides/flat.html', 'w').write(s)


d = json.load(open(f'{S}/deck.json'))
o2 = [x for x in d['order'] if x not in ('actwhere', 'actexp', 'act', 'offdata', 'fronts')]
i = o2.index('divact') + 1; o2[i:i] = ['actwhere', 'actexp', 'act']; j = o2.index('divapp') + 1; o2[j:j] = ['offdata', 'fronts']; d['order'] = o2
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(o2[11:24], len(o2))
