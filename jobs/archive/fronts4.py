import json, os, re
S = os.environ["DECK"]
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; TEAL = '#5FD4C4'; DARK = '#0F1B2D'
E4 = ['AntMaze', 'FourRoom', 'Push-T', 'Cube']
def mix(c0, c1, t): return '#%02X%02X%02X' % tuple(round(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))
STOPS = [(50, (0x2E, 0x9E, 0x6B)), (75, (0xE0, 0xB0, 0x40)), (100, (0xD9, 0x53, 0x4F))]
def colA(v):
    v = max(50, min(100, v))
    for (v0, c0), (v1, c1) in zip(STOPS[:-1], STOPS[1:]):
        if v <= v1: return mix(c0, c1, (v - v0) / (v1 - v0)), (DARK if 62 <= v <= 88 else '#FFFFFF')
BG = (0x1C, 0x2E, 0x4A)
def colB(rel): t = max(0, min(1, rel / 60)); return mix(BG, (0x5F, 0xD4, 0xC4), t), (DARK if t > 0.5 else INK)
ROWS = [('1 · Unrealistic actions', '2519d0a6622a49861121c50724e01d1e', 180, 40, 'S: the mean distance from a chosen action to its nearest training action, over the same distance among training actions.', 'Fix: residual', [92, 89, 56, 52],
         [(-6, '34× to 32×', False), (-20, '24× to 19×', True), (8, '26× to 28×', False), (-14, '21× to 18×', False)]),
        ('2 · Unrealistic waypoints', '04f2c578f77ff5d24727af6f92e5f18a', 114, 40, 'u: the distance from the state at the next plan to the waypoint, over the distance from the state when the waypoint was set.', 'Fix: residual', [89, 71, 83, 62],
         [(-9, '0.45 to 0.41', False), (8, '0.06 to 0.07', False), (-9, '0.27 to 0.25', False), (-8, '0.18 to 0.16', False)]),
        ('3 · Under-reach', 'af194504912c273df7c1cb8ea0b6fbeb', 97, 40, 'r: the imagined distance from the end of the first plan to the goal, over the distance from the start to the goal.', 'Fix: length loss', [70, 78, 78, 51],
         [(-98, '69% to 1%', True), (-99, '59% to 1%', True), (None, '5% to 7%', False), (None, '1% to 0%', False)])]
CW, CH, GAP = 160, 112, 8; LW = 270
BIG = "font-family:'Space Grotesk', Arial, sans-serif; font-weight:600; line-height:1"
def cell(w, bg, inner): return f'<div style="width:{w}px; flex:none; height:{CH}px; display:flex; flex-direction:column; gap:7px; align-items:center; justify-content:center; border-radius:10px; background:{bg}">{inner}</div>'
def panel(title, sub, heads, w, rows):
    hd = ''.join(f'<p style="width:{w}px; flex:none; text-align:center; font-size:21px; font-weight:600; color:{GREY}">{h}</p>' for h in heads)
    return (f'<div style="display:flex; flex-direction:column; gap:{GAP}px; flex:none"><p style="font-size:24px; font-weight:600; color:{INK}">{title}</p><p style="font-size:19px; color:{SOFT}">{sub}</p>'
            f'<div style="display:flex; flex-direction:row; gap:{GAP}px; height:30px; align-items:flex-end">{hd}</div>' + ''.join(f'<div style="display:flex; flex-direction:row; gap:{GAP}px">{r}</div>' for r in rows) + '</div>')
ra, rb, lab = [], [], ''
for name, blob, iw, ih, alt, fix, auc, fx in ROWS:
    lab += (f'<div style="height:{CH}px; display:flex; flex-direction:column; gap:5px; justify-content:center"><p style="font-size:22px; font-weight:600; color:{INK}">{name}</p>'
            f'<img src="/_blob/{blob}" alt="{alt}" style="display:block; width:{iw}px; height:{ih}px"><p style="font-size:18px; font-weight:600; color:{TEAL}">{fix}</p></div>')
    a = ''
    for v in auc:
        bg, fg = colA(v); a += cell(CW, bg, f'<p style="{BIG}; font-size:42px; color:{fg}">{v}%</p>')
    ra.append(a); b = ''
    for rel, sub, clear in fx:
        bg, fg = colB(max(25, -rel) if clear else 0); big = 'none' if rel is None else ('−%d%%' % -rel if rel < 0 else '+%d%%' % rel)
        if not clear: fg = GREY
        b += cell(CW, bg, f'<p style="{BIG}; font-size:38px; color:{fg}">{big}</p><p style="font-size:18px; color:{fg}">{sub}</p>')
    rb.append(b)
labcol = f'<div style="width:{LW}px; flex:none; display:flex; flex-direction:column; gap:{GAP}px"><div style="height:{24 + 19 + 30 + 3 * GAP + 18}px"></div>{lab}</div>'
pa = panel('Where the failure matters', 'How often a failed task has the larger value', E4, CW, ra)
pb = panel('Where the fix acts', 'How much the fix lowers the same value, on the same tasks', E4, CW, rb)
old = open(f'{S}/slides/fronts.html').read(); oa = re.search(r'<aside>(.*?)</aside>', old, re.S).group(1)
oa = oa.split(' WHERE THE FIX ACTS:')[0]
NOTE = ('Left: 50% is no link; red means the failure goes with failed tasks. Right: the same three values on the same tasks, without and with the fix. Dim cells are inside the spread of the 3 seeds. '
        'The length loss removes under-reach in navigation. The residual lowers the actions’ distance in FourRoom only, and does not clearly lower missed waypoints anywhere.')
EXTRA = (' WHERE THE FIX ACTS: the right map uses the same three values as the left map, S, u and r, measured on the same 50 evaluation tasks. Rows 1 and 2: models with variable lengths and the length loss, without and with the residual, 3 training seeds each. '
         'Row 3: the fixed-stride model, one seed, against 3 models with variable lengths and the length loss. Each number is the median over tasks, averaged over seeds. A cell is bright only when every seed with the fix is below every seed without it. '
         'In Push-T and Cube the fixed-stride plan already reaches the goal, so there is no under-reach to lower and the cell reads none. '
         'So on the tasks the residual raises success without clearly lowering how far the chosen actions are from the data, except in FourRoom, or how much of the way to a waypoint is left. '
         'What the residual does lower is measured on held-out training data and is on the before-and-after slide: W, the waypoints\' distance from the real path, and the imagined move for an action pushed 4 times beyond the data. '
         'Cell by cell, 7 of the 12 cells agree between the two maps: a failure that matters and is lowered, or one that does not matter and is not. The 5 that disagree are AntMaze actions, the three waypoint cells where the failure matters, and Push-T under-reach.')
html = f'''<section id="fronts" class="dense">
<div class="seedkey"><p class="chip sm">37 logged models</p></div>
<p class="eyebrow">THE PROBLEM · WHERE EACH FAILURE MATTERS</p>
<h2>Where is each failure a problem?</h2>
<p class="ans">Each matters in navigation. Only under-reach is clearly lowered by its fix.</p>
<div style="display:flex; flex-direction:row; gap:24px; align-items:flex-start">
{labcol}
{pa}
{pb}
</div>
<p class="note">{NOTE}</p>
<aside>{oa}{EXTRA}</aside>
</section>
'''
open(f'{S}/slides/fronts.html', 'w').write(html)
print('written', len(html))
