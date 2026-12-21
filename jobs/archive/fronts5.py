import json, os, sys
S = os.environ["DECK"]; B1, B2 = sys.argv[1], sys.argv[2]
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; TEAL = '#5FD4C4'; DARK = '#0F1B2D'
E4 = ['AntMaze', 'FourRoom', 'Push-T', 'Cube']
def mix(c0, c1, t): return '#%02X%02X%02X' % tuple(round(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))
STOPS = [(0.0, (0x2E, 0x9E, 0x6B)), (0.6, (0xE0, 0xB0, 0x40)), (1.2, (0xD9, 0x53, 0x4F))]
def colA(v):
    v = max(0.0, min(1.2, v))
    for (v0, c0), (v1, c1) in zip(STOPS[:-1], STOPS[1:]):
        if v <= v1: return mix(c0, c1, (v - v0) / (v1 - v0)), (DARK if 0.3 <= v <= 0.9 else '#FFFFFF')
BG = (0x1C, 0x2E, 0x4A)
def colB(rel): t = max(0, min(1, rel / 60)); return mix(BG, (0x5F, 0xD4, 0xC4), t), (DARK if t > 0.5 else INK)
def colC(c): t = max(0, min(1, (c - 0.4) / 0.6)); return mix(BG, (0xF2, 0xB5, 0x44), t), (DARK if t > 0.5 else INK)
COS = [[0.95, 0.90, 0.71], [0.93, 0.77, 0.86], [0.71, 0.39, 0.99]]
ROWS = [('1 · Unrealistic actions', B1, 167, 40, 'O: the median imagined move for an action pushed beyond the data, over the median real move.', 'Fix: residual',
         [(1.02, '1.02'), (1.23, '1.23'), (1.19, '1.19'), (1.04, '1.04')], [(21, '1.02 to 0.81'), (59, '1.23 to 0.51'), (43, '1.19 to 0.68'), (25, '1.04 to 0.78')]),
        ('2 · Unrealistic waypoints', B2, 174, 40, 'W: the mean distance from an imagined waypoint to the real state, over the size of the real move.', 'Fix: residual',
         [(0.77, '0.77'), (1.11, '1.11'), (0.43, '0.43'), (0.62, '0.62')], [(12, '0.77 to 0.68'), (14, '1.11 to 0.95'), (30, '0.43 to 0.30'), (37, '0.62 to 0.39')]),
        ('3 · Under-reach', '/_blob/af194504912c273df7c1cb8ea0b6fbeb', 97, 40, 'r: the imagined distance from the end of the first plan to the goal, over the distance from the start to the goal.', 'Fix: length loss',
         [(0.69, '69%'), (0.59, '59%'), (0.05, '5%'), (0.01, '1%')], [(98, '69% to 1%'), (99, '59% to 1%'), (None, '5% to 7%'), (None, '1% to 0%')])]
CW, CH, GAP = 112, 106, 6; LW = 250; CW3 = 118
BIG = "font-family:'Space Grotesk', Arial, sans-serif; font-weight:600; line-height:1"
def cell(w, bg, inner, extra=''): return f'<div style="width:{w}px; flex:none; height:{CH}px; display:flex; flex-direction:column; gap:6px; align-items:center; justify-content:center; border-radius:9px; background:{bg}; box-sizing:border-box; {extra}">{inner}</div>'
def panel(title, sub, heads, w, rows):
    hd = ''.join(f'<p style="width:{w}px; flex:none; text-align:center; font-size:18px; line-height:1.15; font-weight:600; color:{GREY}">{h}</p>' for h in heads)
    return (f'<div style="display:flex; flex-direction:column; gap:{GAP}px; flex:none"><p style="font-size:23px; font-weight:600; color:{INK}">{title}</p><p style="font-size:18px; color:{SOFT}">{sub}</p>'
            f'<div style="display:flex; flex-direction:row; gap:{GAP}px; height:44px; align-items:flex-end">{hd}</div>' + ''.join(f'<div style="display:flex; flex-direction:row; gap:{GAP}px">{r}</div>' for r in rows) + '</div>')
ra, rb, rc, lab = [], [], [], ''
for i, (name, blob, iw, ih, alt, fix, sizes, fx) in enumerate(ROWS):
    lab += (f'<div style="height:{CH}px; display:flex; flex-direction:column; gap:5px; justify-content:center"><p style="font-size:21px; font-weight:600; color:{INK}">{name}</p>'
            f'<img src="{blob}" alt="{alt}" style="display:block; width:{iw}px; height:{ih}px"><p style="font-size:17px; font-weight:600; color:{TEAL}">{fix}</p></div>')
    a = ''
    for v, txt in sizes:
        bg, fg = colA(v); a += cell(CW, bg, f'<p style="{BIG}; font-size:36px; color:{fg}">{txt}</p>')
    ra.append(a); b = ''
    for rel, sub in fx:
        bg, fg = colB(rel or 0); big = ('−%d%%' % rel) if rel else 'none'
        b += cell(CW, bg, f'<p style="{BIG}; font-size:32px; color:{fg}">{big}</p><p style="font-size:15px; color:{fg}">{sub}</p>')
    rb.append(b); c = ''
    for j in range(3):
        bg, fg = colC(COS[i][j]); c += cell(CW3, bg, f'<p style="{BIG}; font-size:32px; color:{fg}">{COS[i][j]:.2f}</p>', f'border:3px solid {INK};' if i == j else '')
    rc.append(c)
labcol = f'<div style="width:{LW}px; flex:none; display:flex; flex-direction:column; gap:{GAP}px"><div style="height:{23 + 18 + 44 + 3 * GAP + 16}px"></div>{lab}</div>'
pa = panel('How large the failure signal is', 'Before the fix. 0 is no problem', E4, CW, ra)
pb = panel('How much of it the fix removes', 'Share removed, with before and after', E4, CW, rb)
pc = panel('Do the two match?', 'Cosine of a signal row and a fix row', ['Residual,<br>far actions', 'Residual,<br>waypoints', 'Length loss,<br>reach'], CW3, rc)
NOTE = ('Left: red is a large signal. Rows 1 and 2 are in real moves; row 3 is the share of the way to the goal left. Middle: brighter means the fix removes more. '
        'Right: the boxed cells pair each signal with its own fix; two unrelated rows give about 0.78. Actions and under-reach match their own fix best. Waypoints do not.')
ASIDE = ('The three signals. O: f is the top-level predictor, a tilde is a real action pushed 4 times further from the average action, s prime is the real next state. '
         'W: s hat k of a star is the k-th imagined waypoint when the planner searches for a real state 4 steps ahead, and s k is the real state. r: s hat H is the imagined end of the first plan, s 0 the start and g the goal. '
         'LEFT: the signal before the fix. Row 1: models with variable lengths and the length loss, no residual. Row 2: the model without the residual, at the fixed stride except in FourRoom, where both models have variable lengths and the length loss. '
         'Row 3: the fixed-stride model at training seed 42, median over the 50 evaluation tasks. Rows 1 and 2 are on held-out training data, means of 3 training seeds. '
         'MIDDLE: the share of the signal removed by the fix, the residual in rows 1 and 2 and variable lengths with the length loss in row 3. In Push-T and Cube the plan already reaches the goal, so there is no under-reach to remove. '
         'RIGHT: the cosine over the 4 environments between a signal row and a share-removed row. The boxed values are 0.95, 0.77 and 0.99. Two rows of 4 unrelated positive numbers give 0.78 on average and 0.97 at the 95th percentile. '
         'Row 1 is close to flat, 1.02 to 1.23, and a flat row has a high cosine with any positive row, so its 0.95 is weak evidence. The under-reach match, 0.99, is the strong one. The waypoint row matches the far-action fix, 0.93, better than its own, 0.77: the residual removes most of W in Cube and Push-T, where W is smallest. '
         'A limit on row 1: O is measured at a push of 4, and the planner\'s own actions are only 1.1 to 1.3 times further out, where the residual changes little. '
         'The link with failure, which this slide showed before: a failed task has the larger value 92, 89, 56 and 52 percent of the time for the chosen actions\' distance from the data, 89, 71, 83 and 62 percent for the share of the way to a waypoint left, and 70, 78, 78 and 51 percent for the first plan\'s shortfall, in AntMaze, FourRoom, Push-T and Cube, over 37 logged models. '
         'On the evaluation tasks those first two values are not clearly lowered by the residual, except the actions\' distance in FourRoom, 24 to 19 times.')
html = f'''<section id="fronts" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">THE PROPOSAL · FAILURES AND THEIR FIXES</p>
<h2>Where is each failure a problem?</h2>
<p class="ans">The length loss removes under-reach. The residual removes 12% to 59% of the other two.</p>
<div style="display:flex; flex-direction:row; gap:22px; align-items:flex-start">
{labcol}
{pa}
{pb}
{pc}
</div>
<p class="note">{NOTE}</p>
<aside>{ASIDE}</aside>
</section>
'''
open(f'{S}/slides/fronts.html', 'w').write(html)
print('written', len(html))
