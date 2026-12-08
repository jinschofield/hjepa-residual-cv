import json, os, sys
S = os.environ["DECK"]; EQ = sys.argv[1]
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'; TEAL = '#5FD4C4'
DATA = [('AntMaze', 54, 0.10, 0.15), ('FourRoom', 25, 0.04, 0.30), ('Push-T', 66, 0.09, 0.27), ('Cube', 30, 0.03, 0.60)]
W, H = 1664, 350; L, R, T, B = 110, 30, 50, 80; pw, ph = W - L - R, H - T - B
Y = lambda v: T + ph * (1 - v / 0.7)
o = []
for t in [0.2, 0.4, 0.6]:
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{AX}" stroke-width="1" stroke-dasharray="3 6"/><text x="{L - 12}" y="{Y(t) + 8:.0f}" font-size="24" fill="{GREY}" text-anchor="end">{t:.1f}</text>')
o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" stroke="{GREY}" stroke-width="2"/>')
o.append(f'<text x="30" y="{T + ph / 2:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 30 {T + ph / 2:.0f})">Success explained (R²)</text>')
o.append(f'<rect x="{L}" y="6" width="22" height="22" rx="4" fill="{GREY}"/><text x="{L + 32}" y="25" font-size="24" fill="{SOFT}">Prediction error</text>'
         f'<rect x="{L + 270}" y="6" width="22" height="22" rx="4" fill="{TEAL}"/><text x="{L + 302}" y="25" font-size="24" fill="{SOFT}">W + O: realistic waypoints and no power for far actions</text>')
gw = pw / 4; bw = 130
for i, (e, n, a, b) in enumerate(DATA):
    cx = L + gw * i + gw / 2
    for j, (v, c) in enumerate([(a, GREY), (b, TEAL)]):
        x = cx - bw - 3 + j * (bw + 6)
        o.append(f'<rect x="{x:.0f}" y="{Y(v):.0f}" width="{bw}" height="{Y(0) - Y(v):.0f}" rx="5" fill="{c}"/><text x="{x + bw / 2:.0f}" y="{Y(v) - 10:.0f}" font-size="28" font-weight="700" fill="{INK}" text-anchor="middle">{v:.2f}</text>')
    o.append(f'<text x="{cx:.0f}" y="{T + ph + 36}" font-size="26" font-weight="600" fill="{INK}" text-anchor="middle">{e}</text><text x="{cx:.0f}" y="{T + ph + 64}" font-size="21" fill="{GREY}" text-anchor="middle">{n} models</text>')
aria = 'Paired bars of the share of success explained across models, prediction error against W plus O. ' + ' '.join(f'{e}: {a:.2f} and {b:.2f}, over {n} models.' for e, n, a, b in DATA)
svg = f'<svg role="img" aria-label="{aria}" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, Arial, sans-serif">' + ''.join(o) + '</svg>'
def card(col, title, blob, iw, ih, alt, text):
    return (f'<div style="flex:1; min-width:0; display:flex; flex-direction:column; gap:8px; padding:14px 20px; border-radius:14px; background:#16263F; border-top:5px solid {col}">'
            f'<p style="font-size:22px; font-weight:600; color:{INK}">{title}</p><img src="{blob}" alt="{alt}" style="display:block; width:{iw}px; height:{ih}px">'
            f'<p style="font-size:19px; line-height:1.3; color:{SOFT}">{text}</p></div>')
DEFS = ('<div style="display:flex; flex-direction:row; gap:20px; align-items:stretch">'
        + card(GREY, 'Prediction error: is the next state right?', '/_blob/636933d473ec4bdc975cc239fe7debe4', 171, 56, 'Epsilon equals the sum over latent dimensions j of the expected squared difference between the imagined and real next state, divided by the sum over j of the variance of the real next state.', 'One step ahead, with the action the data took.')
        + card(TEAL, 'W: are the waypoints on the real path?', '/_blob/94ef4f4974c0df1fd871d60226c79a06', 226, 52, 'W is the mean over waypoints k of the distance from the imagined waypoint under the planner’s actions to the real state, over the size of the real move.', 'The planner’s own actions a*, aimed at a real state 4 steps ahead.')
        + card(TEAL, 'O: do far actions have power?', '/_blob/c7b2e1b3bcbe0b11c7cf97b835b34de0', 217, 52, 'O is the median imagined move for a pushed action, over the median real move.', 'A real action ã pushed 4 times further from the average action.')
        + '</div>')
html = f'''<section id="cmp" class="dense">
<div class="seedkey"><p class="chip sm">175 models</p></div>
<p class="eyebrow">THE PROPOSAL · A BETTER PREDICTOR</p>
<h2>Do W and O predict success better than prediction error?</h2>
<p class="ans">Yes, in all four. In Cube they explain 60% of success against 3%.</p>
{svg}
{DEFS}
<p class="note">Each bar is a straight-line fit of success across the models of an environment. On model families left out of the fit, W + O still predicts in Push-T and Cube (0.16 and 0.44) and not in navigation; prediction error predicts in none.</p>
<aside>The fits: success is fitted as a constant plus a slope on W plus a slope on O, against a constant plus a slope on the log of the prediction error; R squared is one minus the sum of squared errors of the fit over the sum of squared distances of success from its mean. In the formulas s is the top-level state, s hat the imagined one, s prime the real next state and f the top-level predictor. W is the waypoints' distance from the real path at 4 steps, with the planner's own search, on held-out training data. O is the imagined move for a real action pushed 4 times further from the average action, in real moves. Epsilon is the one-step prediction error of the top level. The models are every level-2 model on a frozen lower level that has all three measures and success of at least 15: 54, 25, 66 and 30. Success is the mean of 3 planner seeds. The fit with W and O has two slopes and the fit with prediction error has one, which helps W + O a little in an in-sample comparison. W alone, one slope: 0.03, 0.29, 0.24 and 0.48, so it beats prediction error in three of four with the same number of slopes. Informed empowerment on the same models: 0.18, 0.20, 0.01 and 0.02. With all seeds of a model family held out together: prediction error minus 0.04, minus 0.32, 0.00 and minus 0.24; informed empowerment plus 0.07, minus 0.24, minus 0.15 and minus 0.23; W alone minus 0.09, plus 0.08, plus 0.16 and plus 0.34; W + O minus 0.01, minus 0.30, plus 0.16 and plus 0.44. FourRoom has only 10 model families, so its held-out value is unstable. The prediction-error slide near the start shows 0.12, 0.06, 0.09 and 0.05; those are the same fit on slightly larger sets of models.</aside>
</section>
'''
open(f'{S}/slides/cmp.html', 'w').write(html)
d = json.load(open(f'{S}/deck.json')); o2 = [x for x in d['order'] if x != 'cmp']; o2.insert(o2.index('div3'), 'cmp'); d['order'] = o2
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print([(i + 1, x) for i, x in enumerate(o2)][13:19], len(o2))
