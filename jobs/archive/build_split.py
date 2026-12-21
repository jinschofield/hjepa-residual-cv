# Nov 30: two decks split from the main one. Reads the main deck's files, writes only to the two new folders.
import json, math, os, re, shutil
SP = '/tmp/claude-4775527/-home-js16012-projects-invariance-aware-bonus-experiments/bf610189-b00a-4d65-aade-50fd8055a75f/scratchpad'
SRC = f'{SP}/hjepa_deck2/project'
R = f'{SP}/hjepa_deck_resid/project'; L = f'{SP}/hjepa_deck_len/project'
for d in (R, L): os.makedirs(f'{d}/slides', exist_ok=True)
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'; TEAL = '#5FD4C4'; AMB = '#F2B544'; RED = '#E88F8F'; DARK = '#0F1B2D'
E4 = ['AntMaze', 'FourRoom', 'Push-T', 'Cube']
F = 'font-family="Inter, Arial, sans-serif"'
src = lambda n: open(f'{SRC}/slides/{n}.html').read()
def put(d, n, html):
    assert html.count('<section') == 1 and f'<section id="{n}"' in html, n
    open(f'{d}/slides/{n}.html', 'w').write(html)
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:70], s.count(a)); return s.replace(a, b)
def aside(s): return re.search(r'<aside>(.*?)</aside>', s, re.S).group(1)
def set_aside(s, t):
    m = re.search(r'<aside>.*?</aside>', s, re.S); return s[:m.start()] + '<aside>' + t + '</aside>' + s[m.end():]

def bars(groups, series, ymax, ticks, fmt, aria, W=1664, H=440, bw=130, tf=None, sub=None, ylab=None, L_=110, B_=86, gdy=36):
    Rm, T = 30, 56; pw, ph = W - L_ - Rm, H - T - B_; Y = lambda v: T + ph * (1 - v / ymax); o = []; tf = tf or (lambda t: f'{t:g}')
    for t in ticks:
        o.append(f'<line x1="{L_}" x2="{L_ + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{AX}" stroke-width="1" stroke-dasharray="3 6"/><text x="{L_ - 12}" y="{Y(t) + 8:.0f}" font-size="24" fill="{GREY}" text-anchor="end">{tf(t)}</text>')
    o.append(f'<line x1="{L_}" x2="{L_ + pw}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" stroke="{GREY}" stroke-width="2"/>')
    if ylab: o.append(f'<text x="30" y="{T + ph / 2:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 30 {T + ph / 2:.0f})">{ylab}</text>')
    x = L_
    for name, c, _ in series:
        o.append(f'<rect x="{x:.0f}" y="6" width="22" height="22" rx="4" fill="{c}"/><text x="{x + 32:.0f}" y="25" font-size="24" fill="{SOFT}">{name}</text>'); x += 32 + len(name) * 13.0 + 44
    gw = pw / len(groups); ns = len(series)
    for i, g in enumerate(groups):
        cx = L_ + gw * i + gw / 2
        for j, (_, c, vals) in enumerate(series):
            v = vals[i]; bx = cx - ns * (bw + 6) / 2 + 3 + j * (bw + 6); top, bot = (Y(v), Y(0)) if v >= 0 else (Y(0), Y(v))
            o.append(f'<rect x="{bx:.0f}" y="{top:.0f}" width="{bw}" height="{max(3, bot - top):.0f}" rx="5" fill="{c}"/><text x="{bx + bw / 2:.0f}" y="{top - 10:.0f}" font-size="26" font-weight="700" fill="{INK}" text-anchor="middle">{fmt(v)}</text>')
        o.append(f'<text x="{cx:.0f}" y="{T + ph + gdy}" font-size="26" font-weight="600" fill="{INK}" text-anchor="middle">{g}</text>')
        if sub: o.append(f'<text x="{cx:.0f}" y="{T + ph + 68}" font-size="21" fill="{GREY}" text-anchor="middle">{sub[i]}</text>')
    return f'<svg role="img" aria-label="{aria}" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {F}>' + ''.join(o) + '</svg>'

# ---------------------------------------------------------------- shared files
for d in (R, L): shutil.copy(f'{SRC}/deck.css', f'{d}/deck.css')
base = json.load(open(f'{SRC}/deck.json'))

# ================================================================ DECK R
put(R, 'cover', '''<section id="cover">
<p class="eyebrow">HIERARCHICAL JEPA · THE RESIDUAL PREDICTOR</p>
<h1>How do you keep a hierarchical world model from hallucinating when it plans?</h1>
<div class="spacer"></div>
<p class="lead">Have the top level predict the change of the state, on a frozen lower level. Success rises 8 to 14 points in all four environments.</p>
<p class="note">Jin Schofield</p>
<aside>This deck is the residual predictor’s part of the November 29 deck, with the corrections of November 30. A companion deck covers variable lengths and the length loss. The full deck stays as it is. Each slide asks one question and answers it first. A chip at the top right says how many training seeds are behind the numbers. The notes give the exact definition behind each number, and say where the evidence is thin.</aside>
</section>
''')
for n in ['plan', 'abstr', 'pe', 'idwm', 'tradeoff', 'cmp', 'check', 'where', 'flat', 'far', 'resid', 'freeze', 'sum1', 'actwhere', 'actresp', 'sum2',
          'divapp', 'actexp', 'actpush', 'offdata', 'predict', 'stray', 'strayr2', 'prederr', 'emp']:
    shutil.copy(f'{SRC}/slides/{n}.html', f'{R}/slides/{n}.html')
# thesis: two failures
s = src('thesis'); parts = s.split('<div class="qcard tight">'); assert len(parts) == 4
c2 = parts[2]; c3 = parts[3]; tail = c3[c3.index('</div>\n</div>') + len('</div>\n'):]          # after the third card: closes .cols and the rest
s = parts[0] + '<div class="qcard tight">' + parts[1] + '<div class="qcard tight">' + c2 + tail
s = rep(s, 'Three things then go wrong.', 'Two things then go wrong.')
s = rep(s, 'so none of the three shows in prediction error', 'so neither shows in prediction error')
a = aside(s); a = a[:a.index(' Failure 3 is')] + ' A third failure, plans that stop short of a far goal, is the subject of the companion deck on variable lengths.'
put(R, 'thesis', set_aside(s, a))
# prob3: two cards
s = src('prob3'); CARD = '<div style="flex:1; min-width:0; display:flex; flex-direction:column; gap:10px; padding:22px 26px; border-radius:16px; background:#16263F">'
parts = s.split(CARD); assert len(parts) == 4
c3 = parts[3]; tail = c3[c3.index('</div>\n</div>') + len('</div>\n'):]
s = parts[0] + CARD + parts[1] + CARD + parts[2] + tail
a = aside(s); a = a[:a.index(' Card 3:')]
put(R, 'prob3', set_aside(s, a))
# fix: the residual only
put(R, 'fix', f'''<section id="fix" class="dense">
<p class="eyebrow">THE PROPOSAL</p>
<h2>What is the fix?</h2>
<p class="ans">Make the atomic pieces of a plan faithful to the training data.</p>
<div style="display:flex; flex-direction:row; gap:36px; align-items:stretch">
<div style="flex:1; min-width:0; display:flex; flex-direction:column; gap:10px; padding:22px 30px; border-radius:16px; background:#16263F">
<p style="font-size:22px; font-weight:600; letter-spacing:3px; color:#F2B544">1 · REALISTIC WAYPOINTS</p>
<p style="font-size:28px; font-weight:600; line-height:1.2; color:#E8EEF4">Short routes resemble those in the data</p>
<img src="/_blob/e06a2cb33a48f91006938079fb96a128" alt="a star is the action sequence that minimises the squared distance between the imagined state after K steps and the real state after K steps. W is the mean over the K minus 1 steps in between of the distance between the imagined state under a star and the real state, divided by the size of the real move. W should be small." style="display:block; width:730px; height:82px">
<p style="font-size:22px; line-height:1.3; color:#C9D6E3">s₀ … s_K is a real short trip, K = 4. The planner searches from s₀ to s_K. Its waypoints ŝ_k should land on the real states s_k.</p>
</div>
<div style="flex:1; min-width:0; display:flex; flex-direction:column; gap:10px; padding:22px 30px; border-radius:16px; background:#16263F">
<p style="font-size:22px; font-weight:600; letter-spacing:3px; color:#F2B544">2 · REALISTIC ACTIONS</p>
<p style="font-size:28px; font-weight:600; line-height:1.2; color:#E8EEF4">Little power to out-of-distribution actions</p>
<img src="/_blob/ba0a4a081d4c7a4737f3a030f4a51e60" alt="O is the median distance the imagined next state moves for a pushed action, divided by the median size of a real move. O should be small. The pushed action is the average action plus 4 times the real action minus the average action." style="display:block; width:600px; height:76px">
<p style="font-size:22px; line-height:1.3; color:#C9D6E3">ã is a real action pushed 4 times further from the average action ā. The model should imagine little movement for it.</p>
</div>
</div>
<div style="display:flex; flex-direction:column; gap:10px; padding:16px 30px; border-radius:16px; background:#16263F; border-left:6px solid #5FD4C4">
<p style="font-size:22px; font-weight:600; color:#5FD4C4">Given by the residual predictor, on a frozen lower level</p>
<img src="/_blob/879d073a4ac8aa5b88f1a59fb88f715f" alt="The imagined next state equals the current state plus the network output g of the state and the action, in place of the network output alone." style="display:block; width:558px; height:34px">
<p style="font-size:22px; line-height:1.3; color:#C9D6E3">The network g outputs the change of the latent state, not the next state. The lower level is trained first and then frozen.</p>
</div>
<aside>This is the proposal. Theme 1 keeps each short piece of a plan faithful to the training data: a short route should pass through states a real trip passed through, and an action the data never held should not move the imagined state far. W and O are the two measures of that. Residual predictor: the top-level network g outputs the change of the latent state, and the imagined next state is the current state plus that change; plain H-JEPA has the network output the next state directly. Both take the latent action as input. Every action in these formulas is a top-level latent action, a vector of 4 numbers. In planning the residual adds one vector sum. The frozen lower level means the top level is trained in a second run. A caution on the second card: O is measured at a push of 4, and the planner’s own actions are only 1.1 to 1.3 times further out; the slide on what is not shown takes this up.</aside>
</section>
''')
# before and after: the two residual cards
def card(lab, head, svg, cap): return (f'<div style="flex:1; min-width:0; display:flex; flex-direction:column; gap:10px; padding:22px 26px; border-radius:16px; background:#16263F">'
    f'<p style="font-size:22px; font-weight:600; letter-spacing:3px; color:#F2B544">{lab}</p><p style="font-size:26px; font-weight:600; line-height:1.2; color:#E8EEF4">{head}</p>{svg}<p style="font-size:21px; line-height:1.3; color:#5FD4C4; font-weight:600">{cap}</p></div>')
f2 = lambda v: f'{v:.2f}'
SER = lambda a, b: [('Without the residual', GREY, a), ('With the residual', TEAL, b)]
g1 = bars(E4, SER([0.77, 1.11, 0.43, 0.62], [0.68, 0.95, 0.30, 0.39]), 1.3, [0.5, 1.0], f2, 'Waypoints off the real path, W, without and with the residual. AntMaze 0.77 and 0.68. FourRoom 1.11 and 0.95. Push-T 0.43 and 0.30. Cube 0.62 and 0.39.', W=760, H=400, bw=66, L_=60, B_=50)
g2 = bars(E4, SER([1.02, 1.23, 1.19, 1.04], [0.81, 0.51, 0.68, 0.78]), 1.45, [0.5, 1.0], f2, 'Imagined move for an action pushed 4 times beyond the data, O, without and with the residual. AntMaze 1.02 and 0.81. FourRoom 1.23 and 0.51. Push-T 1.19 and 0.68. Cube 1.04 and 0.78.', W=760, H=400, bw=66, L_=60, B_=50)
put(R, 'ba', f'''<section id="ba" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">THE PROPOSAL · BEFORE AND AFTER</p>
<h2>Does the residual move these two values?</h2>
<p class="ans">Yes, both, in all four environments.</p>
<div style="display:flex; flex-direction:row; gap:26px; align-items:stretch">
{card('REALISTIC WAYPOINTS', 'Short routes get closer to the data’s', g1, 'W, waypoints off the real path. Lower is better.')}
{card('REALISTIC ACTIONS', 'Far actions lose power', g2, 'O, imagined move for a far action. Lower is better.')}
</div>
<aside>Each pair is the same model without and with the residual predictor, mean of 3 training seeds, on held-out training data. Left: W at 4 steps with the planner’s own search; in FourRoom both models have variable lengths with the length loss, in the other three both are at the fixed stride. Right: the median imagined move for a real action pushed 4 times further from the average action, in real moves, for models with variable lengths and the length loss, without and with the residual. The planner’s own actions are only 1.1 to 1.3 times further out, and at that push the residual changes little. These comparisons show that the residual moves each value. They do not show that the moved value is why success rises.</aside>
</section>
''')
# evidence: the residual alone
gv = bars(E4, [('Gain in tasks solved from the residual', TEAL, [14.0, 11.3, 8.3, 12.9])], 18, [5, 10, 15], lambda v: f'+{v:.1f}', 'Bars of the gain in tasks solved from the residual predictor on its own. AntMaze plus 14.0, from 35.1 to 49.1. FourRoom plus 11.3, from 88.7 to 100. Push-T plus 8.3, from 39.3 to 47.6. Cube plus 12.9, from 43.1 to 56.0.',
          H=470, bw=180, sub=['35.1 to 49.1', '88.7 to 100', '39.3 to 47.6', '43.1 to 56.0'], ylab='Points of success')
put(R, 'evid', f'''<section id="evid" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">THE PROPOSAL · THE EVIDENCE</p>
<h2>Does the residual help on its own?</h2>
<p class="ans">Yes, in all four: 8 to 14 points.</p>
{gv}
<p class="note">Each bar is the residual added on its own, against the same model without it. In FourRoom both models have variable lengths with the length loss; a fixed-stride residual model is not trained there yet.</p>
<aside>Each bar is an ablation, so the residual is the cause of its gain. The residual predictor against the same model without it, mean of 3 training seeds by 3 planner seeds: 35.1 to 49.1 in AntMaze, 88.7 to 100 in FourRoom, 39.3 to 47.6 in Push-T and 43.1 to 56.0 in Cube. The AntMaze, Push-T and Cube pairs are at the fixed stride. One model can differ by up to 12 points between two evaluations. W, the waypoints off the real path, falls 12, 14, 30 and 37 percent; O, the imagined move for an action pushed beyond the data, falls 21, 59, 43 and 25 percent.</aside>
</section>
''')
# the hinge curve, in the proposal
s = src('act'); s = rep(s, '<section id="act"', '<section id="hinge"'); s = rep(s, 'UNREALISTIC ACTIONS · THE FIX', 'THE PROPOSAL · ARCHITECTURE IN PLACE OF A LOSS')
s = rep(s, '<h2>What does the residual do to unrealistic actions?</h2>', '<h2>Does the residual act like a hinge loss?</h2>')
put(R, 'hinge', s)
# failures and their fix: two rows, no match matrix
def mix(c0, c1, t): return '#%02X%02X%02X' % tuple(round(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))
STOPS = [(0.0, (0x2E, 0x9E, 0x6B)), (0.6, (0xE0, 0xB0, 0x40)), (1.2, (0xD9, 0x53, 0x4F))]
def colA(v):
    v = max(0.0, min(1.2, v))
    for (v0, c0), (v1, c1) in zip(STOPS[:-1], STOPS[1:]):
        if v <= v1: return mix(c0, c1, (v - v0) / (v1 - v0)), (DARK if 0.3 <= v <= 0.9 else '#FFFFFF')
BG = (0x1C, 0x2E, 0x4A)
def colB(rel): t = max(0, min(1, rel / 60)); return mix(BG, (0x5F, 0xD4, 0xC4), t), (DARK if t > 0.5 else INK)
BIG = "font-family:'Space Grotesk', Arial, sans-serif; font-weight:600; line-height:1"
def heat(rows, CW=160, CH=124, GAP=8, LW=270):
    def cell(bg, inner): return f'<div style="width:{CW}px; flex:none; height:{CH}px; display:flex; flex-direction:column; gap:7px; align-items:center; justify-content:center; border-radius:10px; background:{bg}">{inner}</div>'
    def panel(title, sub, rs):
        hd = ''.join(f'<p style="width:{CW}px; flex:none; text-align:center; font-size:21px; font-weight:600; color:{GREY}">{h}</p>' for h in E4)
        return (f'<div style="display:flex; flex-direction:column; gap:{GAP}px; flex:none"><p style="font-size:24px; font-weight:600; color:{INK}">{title}</p><p style="font-size:19px; color:{SOFT}">{sub}</p>'
                f'<div style="display:flex; flex-direction:row; gap:{GAP}px; height:30px; align-items:flex-end">{hd}</div>' + ''.join(f'<div style="display:flex; flex-direction:row; gap:{GAP}px">{r}</div>' for r in rs) + '</div>')
    ra, rb, lab = [], [], ''
    for name, blob, iw, ih, alt, fix, sizes, fx in rows:
        lab += (f'<div style="height:{CH}px; display:flex; flex-direction:column; gap:5px; justify-content:center"><p style="font-size:22px; font-weight:600; color:{INK}">{name}</p>'
                f'<img src="{blob}" alt="{alt}" style="display:block; width:{iw}px; height:{ih}px"><p style="font-size:18px; font-weight:600; color:{TEAL}">{fix}</p></div>')
        a = ''
        for v, txt in sizes:
            bg, fg = colA(v); a += cell(bg, f'<p style="{BIG}; font-size:42px; color:{fg}">{txt}</p>')
        ra.append(a); b = ''
        for rel, sub in fx:
            bg, fg = colB(rel or 0); big = ('−%d%%' % rel) if rel else 'none'
            b += cell(bg, f'<p style="{BIG}; font-size:38px; color:{fg}">{big}</p><p style="font-size:18px; color:{fg}">{sub}</p>')
        rb.append(b)
    labcol = f'<div style="width:{LW}px; flex:none; display:flex; flex-direction:column; gap:{GAP}px"><div style="height:{24 + 19 + 30 + 3 * GAP + 18}px"></div>{lab}</div>'
    return (f'<div style="display:flex; flex-direction:row; gap:24px; align-items:flex-start">{labcol}' + panel('How large the failure signal is', 'Before the fix. 0 is no problem', ra)
            + panel('How much of it the fix removes', 'Share removed, with before and after', rb) + '</div>')
ROW_O = ('1 · Unrealistic actions', '/_blob/c7b2e1b3bcbe0b11c7cf97b835b34de0', 167, 40, 'O: the median imagined move for an action pushed beyond the data, over the median real move.', 'Fix: residual',
         [(1.02, '1.02'), (1.23, '1.23'), (1.19, '1.19'), (1.04, '1.04')], [(21, '1.02 to 0.81'), (59, '1.23 to 0.51'), (43, '1.19 to 0.68'), (25, '1.04 to 0.78')])
ROW_W = ('2 · Unrealistic waypoints', '/_blob/94ef4f4974c0df1fd871d60226c79a06', 174, 40, 'W: the mean distance from an imagined waypoint to the real state, over the size of the real move.', 'Fix: residual',
         [(0.77, '0.77'), (1.11, '1.11'), (0.43, '0.43'), (0.62, '0.62')], [(12, '0.77 to 0.68'), (14, '1.11 to 0.95'), (30, '0.43 to 0.30'), (37, '0.62 to 0.39')])
ROW_R = ('3 · Under-reach', '/_blob/af194504912c273df7c1cb8ea0b6fbeb', 97, 40, 'r: the imagined distance from the end of the first plan to the goal, over the distance from the start to the goal.', 'Fix: length loss',
         [(0.69, '69%'), (0.59, '59%'), (0.05, '5%'), (0.01, '1%')], [(98, '69% to 1%'), (99, '59% to 1%'), (None, '5% to 7%'), (None, '1% to 0%')])
put(R, 'fronts', f'''<section id="fronts" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">THE PROPOSAL · FAILURES AND THEIR FIX</p>
<h2>Where is each failure a problem?</h2>
<p class="ans">Far actions have power in all four. The residual removes 12% to 59% of each signal.</p>
{heat([ROW_O, ROW_W])}
<p class="note">Left: red is a large signal, in real moves. Right: brighter means the residual removes more; the small line is before and after. For far actions it removes most where the signal is largest, in FourRoom and Push-T. For waypoints it removes most in Cube and Push-T, where the signal is smallest.</p>
<aside>The two signals. O: f is the top-level predictor, a tilde is a real action pushed 4 times further from the average action, s prime is the real next state. W: s hat k of a star is the k-th imagined waypoint when the planner searches for a real state 4 steps ahead, and s k is the real state. Left: the signal before the fix, on held-out training data, means of 3 training seeds. Row 1: models with variable lengths and the length loss, no residual. Row 2: the model without the residual, at the fixed stride except in FourRoom, where both models have variable lengths and the length loss. Right: the share of the signal removed by the residual. Over the 4 environments, the correlation between the size of a signal and the share removed is plus 0.97 for far actions and minus 0.71 for waypoints; with 4 points, unrelated rows exceed 0.90 one time in twenty. A limit on row 1: O is measured at a push of 4, and the planner’s own actions are only 1.1 to 1.3 times further out, where the residual changes little. The link with failure on the evaluation tasks: a failed task has the larger value 92, 89, 56 and 52 percent of the time for the chosen actions’ distance from the data, and 89, 71, 83 and 62 percent for the share of the way to a waypoint left, in AntMaze, FourRoom, Push-T and Cube, over 37 logged models.</aside>
</section>
''')
# compute: the residual alone
DATA = [('AntMaze', 10.5, 35.2, 35.1, 49.1), ('FourRoom', 6.5, 34.7, 88.7, 100.0), ('Push-T', 10.1, 34.7, 39.3, 47.6), ('Cube', 2.5, 34.7, 43.1, 56.0)]
def cost_panels():
    W, H = 416, 430; Lm, Rm, T, B = 74, 16, 30, 86; pw, ph = W - Lm - Rm, H - T - B
    X = lambda v: Lm + pw * (math.log10(v) - math.log10(1.5)) / (math.log10(60) - math.log10(1.5)); Y = lambda v: T + ph * (1 - v / 105); out = []
    for k, (env, hj, idw, s0, s1) in enumerate(DATA):
        o = []
        for t in [25, 50, 75, 100]:
            o.append(f'<line x1="{Lm}" x2="{Lm + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{AX}" stroke-width="1" stroke-dasharray="3 6"/><text x="{Lm - 10}" y="{Y(t) + 7:.0f}" font-size="21" fill="{GREY}" text-anchor="end">{t}</text>')
        o.append(f'<line x1="{Lm}" y1="{T}" x2="{Lm}" y2="{T + ph}" stroke="{GREY}" stroke-width="2"/><line x1="{Lm}" y1="{T + ph}" x2="{Lm + pw}" y2="{T + ph}" stroke="{GREY}" stroke-width="2"/>')
        for t in [2, 5, 10, 20, 50]:
            o.append(f'<text x="{X(t):.0f}" y="{T + ph + 28}" font-size="21" fill="{GREY}" text-anchor="middle">{t}</text><line x1="{X(t):.0f}" x2="{X(t):.0f}" y1="{T + ph}" y2="{T + ph + 7}" stroke="{GREY}" stroke-width="2"/>')
        o.append(f'<line x1="{X(idw):.0f}" y1="{T}" x2="{X(idw):.0f}" y2="{T + ph}" stroke="{AMB}" stroke-width="3" stroke-dasharray="10 8"/><text x="{X(idw) - 8:.0f}" y="{T + ph - 12}" font-size="19" font-weight="600" fill="{AMB}" text-anchor="end">ID-WM</text>')
        o.append(f'<line x1="{X(hj):.0f}" y1="{Y(s0) - 12:.0f}" x2="{X(hj):.0f}" y2="{Y(s1) + 22:.0f}" stroke="{TEAL}" stroke-width="4"/><polygon points="{X(hj):.0f},{Y(s1) + 12:.0f} {X(hj) - 9:.0f},{Y(s1) + 26:.0f} {X(hj) + 9:.0f},{Y(s1) + 26:.0f}" fill="{TEAL}"/>')
        o.append(f'<circle cx="{X(hj):.0f}" cy="{Y(s0):.0f}" r="11" fill="{GREY}" stroke="#0F1B2D" stroke-width="2"/><circle cx="{X(hj):.0f}" cy="{Y(s1):.0f}" r="12" fill="{TEAL}" stroke="#0F1B2D" stroke-width="2"/>')
        side = 1 if X(hj) < Lm + pw * 0.5 else -1; anc = 'start' if side > 0 else 'end'; off = 10 if (Y(s0) - Y(s1)) < 30 else 0
        o.append(f'<text x="{X(hj) + side * 20:.0f}" y="{Y(s1) + 8 - off:.0f}" font-size="22" font-weight="700" fill="{TEAL}" text-anchor="{anc}">{s1:.1f}</text><text x="{X(hj) + side * 20:.0f}" y="{Y(s0) + 8 + off:.0f}" font-size="22" font-weight="600" fill="{GREY}" text-anchor="{anc}">{s0:.1f}</text>')
        o.append(f'<text x="{Lm + pw / 2:.0f}" y="{H - 30}" font-size="22" font-weight="600" fill="{INK}" text-anchor="middle">{env}</text><text x="{Lm + pw / 2:.0f}" y="{H - 6}" font-size="18" fill="{SOFT}" text-anchor="middle">thousand GFLOPs per plan</text>')
        if k == 0: o.append(f'<text x="18" y="{T + ph / 2:.0f}" font-size="21" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 18 {T + ph / 2:.0f})">Tasks solved (%)</text>')
        aria = f'{env}: without the residual {s0} percent and with it {s1} percent, both at {hj} thousand GFLOPs per top-level plan. ID-WM needs {idw} thousand GFLOPs per plan; its success on this task is not measured.'
        out.append(f'<svg role="img" aria-label="{aria}" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {F} style="display:block; flex:none">' + ''.join(o) + '</svg>')
    return ''.join(out)
leg = (f'<div style="display:flex; flex-direction:row; gap:44px; align-items:center; font-size:24px; color:{SOFT}">'
       f'<p><span style="display:inline-block; width:20px; height:20px; border-radius:10px; background:{GREY}; margin-right:10px"></span>Without the residual</p>'
       f'<p><span style="display:inline-block; width:20px; height:20px; border-radius:10px; background:{TEAL}; margin-right:10px"></span>With the residual</p>'
       f'<p><span style="display:inline-block; width:26px; height:0; border-top:3px dashed {AMB}; margin-right:10px; vertical-align:middle"></span>ID-WM’s planning compute</p></div>')
put(R, 'cost', f'''<section id="cost" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">THE PROPOSAL · SUCCESS FOR THE COMPUTE</p>
<h2>What does the gain cost in compute?</h2>
<p class="ans">Nothing in planning: one vector sum. Training needs a second run for the top level.</p>
{leg}
<div style="display:flex; flex-direction:row; gap:0px">{cost_panels()}</div>
<p class="note">Planning: each arrow is the same planner at the same compute, 3 to 14 times less than ID-WM. Training: the top level is trained again on the frozen lower level, about 1 to 2 more GPU-hours per model. ID-WM is shown by its planning compute alone; its success here is not measured.</p>
<aside>Across: the compute of one top-level plan, in thousand GFLOPs, on a log scale: 200 candidates times 90 optimiser steps times the horizon, with the backward pass counted as twice a forward pass, and a predictor of 0.010 to 0.023 GFLOPs per call; horizons are 9, 12, 8 and 2. The residual adds one vector sum per imagined step and no network call. The points are the same pairs as on the evidence slide: at the fixed stride in AntMaze, Push-T and Cube, and with variable lengths and the length loss in both models in FourRoom, where the length head adds 0.8 percent to both. ID-WM: from the paper’s search settings, 300 samples times 30 rounds times 5 subgoals, with a denoiser that I re-implemented at 0.077 GFLOPs per call and 10 sampling steps, which is a low estimate; at 50 steps it is about 5 times more. The paper’s own measurement is 53 seconds per goal against 17 for a deterministic world model. Up: tasks solved, mean of 3 training seeds by 3 planner seeds, 50 tasks each. Training compute is not on this figure. Against H-JEPA trained in one run with both levels together, the frozen lower level costs a second training run for the top level: 1 hour 16 minutes in AntMaze, 2 hours 22 minutes in Push-T and 49 minutes in Cube, on one GPU. My own run with both levels together took 3 hours 12 minutes in Push-T, so the second run adds about three quarters there. These are wall-clock times on shared GPUs, so they are rough. I have not measured ID-WM’s training compute.</aside>
</section>
''')
put(R, 'div3', rep(src('div3'), 'PART 1 OF 3', 'PART 1 OF 2'))
put(R, 'divact', rep(src('divact'), 'PART 2 OF 3', 'PART 2 OF 2'))
def table(rows, w1='40%'):
    return ('<table class="t sm"><tr class="h"><th style="width:%s">%s</th><th>%s</th></tr>' % (w1, rows[0][0], rows[0][1]) + ''.join(f'<tr><td>{a}</td><td class="{c}">{b}</td></tr>' for a, b, c in rows[1:]) + '</table>')
put(R, 'notshown', f'''<section id="notshown" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">STATUS · WHAT IS NOT SHOWN</p>
<h2>What is not shown for the residual?</h2>
<p class="ans">How it works on the tasks. The gain is causal. The mechanism is not identified.</p>
{table([('What I would like to say', 'What the data say'),
  ('It lowers the planner’s unrealistic actions on the tasks', 'Not clearly. Distance from the data: 34× to 32×, 24× to 19×, 26× to 28×, 21× to 18×. Only FourRoom is outside the seed spread', 'mid'),
  ('It lowers missed waypoints on the tasks', 'No: 0.45 to 0.41, 0.06 to 0.07, 0.27 to 0.25, 0.18 to 0.16, all inside the seed spread', 'bad'),
  ('It takes power from the actions the planner picks', 'Those are only 1.1 to 1.3 times further out, inside its margin, where it changes little', 'bad'),
  ('A smaller imagined move is better', 'For in-range actions the residual models imagine the largest move, and in navigation a larger move goes with success', 'bad'),
  ('It replicates on DROID', 'In direction only: error 0.179 to 0.163, skill 0.369 to 0.384, inside the seed spread', 'mid')], w1='38%')}
<div class="spacer"></div>
<p class="note">Each row gives AntMaze, FourRoom, Push-T and Cube in that order. What is shown: the ablation, +8 to +14 points in all four, and lower W and O on held-out training data.</p>
<aside>Rows 1 and 2: the same values as on the problem slide, on the 50 evaluation tasks, for models with variable lengths and the length loss, without and with the residual, median over tasks and mean of 3 training seeds. A change counts as clear only when every seed with the residual is below every seed without it. Row 1 is the distance from the chosen actions to the nearest training action, in units of the training actions’ own spacing. Row 2 is the share of the way to the imagined waypoint that is left after the agent acts. Row 3: the planner’s chosen actions lie 1.09 to 1.27 times as far from the average action as real actions do; the residual’s effect on the imagined move is 1.00, 0.94, 1.01 and 1.02 at a push of 1.25 and falls only for larger pushes. Row 4: the median imagined move for an action drawn from the planner’s allowed range, in real moves, is 0.83, 0.91, 0.99 and 1.03 for the residual models, the largest of any model group; across models the rank correlation of that move with success is plus 0.60 in AntMaze and plus 0.83 in FourRoom. That reads as reach, and it is the opposite sign to little power for far actions. Row 5: DROID is open-loop planning on 16 clips; error is the position error of the planned path and skill is the path score, for models with variable lengths and the length loss, without and with the residual, 3 training seeds by 3 planner seeds.</aside>
</section>
''')
put(R, 'todo', '''<section id="todo" class="light">
<p class="eyebrow">NEXT</p>
<h2>To Do</h2>
<div class="cols">
<div class="col">
<p class="when">THINGS I AM WAITING ON</p>
<ul class="pts">
<li>The waypoint loss in FourRoom: last epoch, then evaluation.</li>
<li>The waypoint loss in AntMaze: epoch 3 of 5, continuation queued.</li>
<li>Planning under a skill prior, all four environments (queued).</li>
</ul>
</div>
<div class="col">
<p class="when">NEXT DIRECTIONS</p>
<ul class="pts">
<li>Perturb each measure in planning, to show that it causes failure.</li>
<li>Optimise a loss on W and on the far-action move.</li>
<li>The fixed-stride residual in FourRoom.</li>
<li>Freezing with a lower level trained alone.</li>
<li>Freeze without retraining the top level.</li>
<li>DROID, or another held-out environment.</li>
</ul>
</div>
</div>
<div class="spacer"></div>
<aside>Waiting: the waypoint loss asks that a plan cover real distance, in real time, through the states a real trip passes through; it is the first loss on W. The skill prior is a small network fitted to the training data that says which top-level actions the data uses from a given state; the planner pays a cost for actions outside it. Next directions. One: perturb a measure at planning time and hold the model fixed, so the perturbation is the only change: push the planner’s actions further from or closer to the data, move the waypoints off the real path. Two: add a training loss that lowers W or the move for far actions directly, and see if success rises. Three: the residual at the fixed stride exists in AntMaze, Push-T and Cube and not in FourRoom. Four: the frozen lower level comes from a model first trained together with a fixed-stride top level; the control is a lower level trained alone, then frozen, with one top level trained on it. It can run now in AntMaze and Push-T. Five: stop the top level’s gradient from reaching the lower level, so both train in one run; the test is Push-T, 37.3 percent frozen against 24.7 trained together. Six: on DROID freezing replicates and the residual moves in the right direction inside the seed spread; a held-out task with success rates is still needed.</aside>
</section>
''')
ORDER_R = ['cover', 'plan', 'abstr', 'pe', 'thesis', 'prob3', 'idwm', 'tradeoff', 'fix', 'ba', 'evid', 'hinge', 'fronts', 'cost', 'cmp',
           'div3', 'check', 'where', 'flat', 'far', 'resid', 'freeze', 'sum1', 'divact', 'actwhere', 'actresp', 'sum2', 'notshown', 'todo',
           'divapp', 'actexp', 'actpush', 'offdata', 'predict', 'stray', 'strayr2', 'prederr', 'emp']
dj = dict(base); dj['createdOnFiles'] = {'v': 1, 'at': '2026-11-30T22:10:00Z'}; dj['title'] = 'The residual predictor: keeping a hierarchical world model from hallucinating'; dj['cover'] = 'cover'; dj['order'] = ORDER_R
dj['sections'] = {'p1': {'description': 'The problem: a planner can exploit the errors of a hierarchical world model. The known fix, the trade-off, and the residual predictor as the proposal.', 'start': 'cover'},
                  'p3': {'description': 'Have realistic plans. The measure, where it matters, and what the residual and freezing do to it.', 'start': 'div3'},
                  'p4': {'description': 'Do not give power to unrealistic actions.', 'start': 'divact'},
                  'p6': {'description': 'What is not shown for the residual, and next steps.', 'start': 'notshown'},
                  'p7': {'description': 'Appendix: supporting slides.', 'start': 'divapp'}}
json.dump(dj, open(f'{R}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
assert sorted(ORDER_R) == sorted(f[:-5] for f in os.listdir(f'{R}/slides')), set(ORDER_R) ^ set(f[:-5] for f in os.listdir(f'{R}/slides'))

# ================================================================ DECK L
put(L, 'cover', '''<section id="cover">
<p class="eyebrow">HIERARCHICAL JEPA · VARIABLE LENGTHS AND THE LENGTH LOSS</p>
<h1>How do you keep a hierarchical world model from hallucinating when it plans?</h1>
<div class="spacer"></div>
<p class="lead">Train on segments of variable length, with a head that must read the length back. In navigation the first plan then reaches the goal: +29.1 points in AntMaze and +18.7 in FourRoom.</p>
<p class="note">Jin Schofield</p>
<aside>This deck is the variable-length part of the November 29 deck, with the corrections of November 30, and it lists what comes with variable lengths. A companion deck covers the residual predictor. The full deck stays as it is. Each slide asks one question and answers it first. A chip at the top right says how many training seeds are behind the numbers. The notes give the exact definition behind each number, and say where the evidence is thin.</aside>
</section>
''')
for n in ['plan', 'abstr', 'pe', 'short', 'shift', 'head', 'lenaxis', 'reach', 'sum3', 'divapp', 'why', 'audit']:
    shutil.copy(f'{SRC}/slides/{n}.html', f'{L}/slides/{n}.html')
s = src('thesis'); s = s.replace('<div class="qcard tight">', '<div class="qcard tight" style="opacity:0.4">', 2)
s = rep(s, 'Three things then go wrong.', 'Three things then go wrong. This deck is about the third.')
s = rep(s, 'An action does not carry how far it goes, so a plan stops short of a far goal.', 'In the planner’s own imagination, a plan ends short of a far goal.')
a = aside(s); a = a[:a.index(' Failure 3 is')] + ' Failure 3 is what variable lengths with the length loss address. At the fixed stride, at the first plan of a navigation task, the imagined plan ends 59 to 69 percent short of the goal; with variable lengths and the length loss it ends 1 percent short. Why is not known: the earlier version of this slide said that an action does not carry how far it goes, and that cause is not shown.'
put(L, 'thesis', set_aside(s, a))
s = src('prob3'); s = s.replace(CARD, CARD[:-2] + '; opacity:0.4">', 2)
s = rep(s, 'Yes, as far as I can tell: tasks that fail are the ones where each is worse.', 'Yes, as far as I can tell. This deck follows the third: plans that stop short.')
put(L, 'prob3', s)
put(L, 'fix', '''<section id="fix" class="dense">
<p class="eyebrow">THE PROPOSAL</p>
<h2>What is the fix?</h2>
<p class="ans">Train on segments of variable length, and make the action carry its length.</p>
<div style="display:flex; flex-direction:row; gap:36px; align-items:stretch">
<div style="flex:1; min-width:0; display:flex; flex-direction:column; gap:12px; padding:22px 30px; border-radius:16px; background:#16263F">
<p style="font-size:22px; font-weight:600; letter-spacing:3px; color:#F2B544">1 · VARIABLE LENGTHS</p>
<p style="font-size:28px; font-weight:600; line-height:1.2; color:#E8EEF4">Each segment has a random length</p>
<img src="/_blob/5e40d32d81085378f0f80d82eef0606e" alt="The segment length l is drawn uniformly from 1, 2 and 3." style="display:block; width:196px; height:34px">
<p style="font-size:22px; line-height:1.3; color:#C9D6E3">A top-level segment covers ℓ lower-level steps, drawn anew for each training segment. The fixed stride always uses 2.</p>
<p style="font-size:22px; line-height:1.3; color:#C9D6E3">The planner then chains these pieces toward goals further than any one piece in the data.</p>
</div>
<div style="flex:1; min-width:0; display:flex; flex-direction:column; gap:12px; padding:22px 30px; border-radius:16px; background:#16263F">
<p style="font-size:22px; font-weight:600; letter-spacing:3px; color:#F2B544">2 · THE LENGTH HEAD</p>
<p style="font-size:28px; font-weight:600; line-height:1.2; color:#E8EEF4">The action must carry its length</p>
<img src="/_blob/9d345c6dca1ba1cc13c94bcbcecf6165" alt="q phi of the length l, given the state and the action, is the softmax over the three lengths of a small network applied to the state and the action joined together." style="display:block; width:407px; height:39px">
<p style="font-size:22px; line-height:1.3; color:#C9D6E3">A small network. It reads the state s_t and the action a_t, and gives a probability for each length.</p>
</div>
</div>
<div style="display:flex; flex-direction:column; gap:10px; padding:16px 30px; border-radius:16px; background:#16263F; border-left:6px solid #5FD4C4">
<p style="font-size:22px; font-weight:600; color:#5FD4C4">Given by the length loss</p>
<img src="/_blob/9ec69bee29f57dc2c23703ef70a49fe7" alt="The loss is the prediction loss plus 0.1 times the cross-entropy of a head q that reads the length l from the state and the action." style="display:block; width:397px; height:38px">
<p style="font-size:22px; line-height:1.3; color:#C9D6E3">CE is the head’s cross-entropy against the true ℓ. It is added to the prediction loss at weight 0.1.</p>
</div>
<aside>This is the proposal. Each training segment has a length drawn uniformly from 1, 2 and 3 lower-level steps, and a small head q must read that length from the state and the action; its cross-entropy is added to the prediction loss at weight 0.1. The length head is a small MLP with 256 hidden units. Its input is the top-level state at the start of the segment joined with the embedded action; its output is one score per length, turned into probabilities by a softmax. In planning it is still called at each imagined step, though the length is set by hand there, which adds under 1 percent to the compute of a plan. The lower level is trained first and then frozen. Every action here is a top-level latent action, a vector of 4 numbers.</aside>
</section>
''')
gl = bars(E4, [('Against the fixed stride', AMB, [29.1, 18.7, -2.2, 6.7]), ('Against variable lengths without the loss', GREY, [20.7, 21.7, -1.4, 1.8])], 34, [10, 20, 30], lambda v: ('+' if v >= 0 else '−') + f'{abs(v):.1f}',
          'Bars of the gain in tasks solved from variable lengths with the length loss. Against the fixed stride: AntMaze plus 29.1, FourRoom plus 18.7, Push-T minus 2.2, Cube plus 6.7. Against variable lengths without the loss: AntMaze plus 20.7, FourRoom plus 21.7, Push-T minus 1.4, Cube plus 1.8.',
          H=470, bw=150, ylab='Points of success', B_=96, gdy=62)
put(L, 'evid', f'''<section id="evid" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">THE PROPOSAL · THE EVIDENCE</p>
<h2>Does the length loss help on its own?</h2>
<p class="ans">Yes in navigation: 19 to 29 points. In manipulation the change is inside the noise.</p>
{gl}
<p class="note">Amber is variable lengths with the length loss against the fixed stride. Grey is the same model against variable lengths without the loss, so in navigation the gain needs the loss. One model can differ by up to 12 points between two evaluations.</p>
<aside>Each bar is an ablation. Amber: variable lengths with the length loss against the fixed stride, mean of 3 training seeds by 3 planner seeds: 35.1 to 64.2 in AntMaze, 70.0 to 88.7 in FourRoom, 39.3 to 37.1 in Push-T and 43.1 to 49.8 in Cube. Grey: against the same variable lengths without the loss the gain is 20.7, 21.7, minus 1.4 and 1.8. Variable lengths without the loss solve about the same as the fixed stride. The length is read from the action 0.95 to 1.00 of the time with the loss and 0.35 to 0.46 without it; chance is 0.33.</aside>
</section>
''')
put(L, 'div4', rep(src('div4'), 'PART 3 OF 3', 'THE EVIDENCE'))
put(L, 'baggage', f'''<section id="baggage" class="dense">
<p class="eyebrow">STATUS · WHAT COMES WITH IT</p>
<h2>What comes with variable lengths?</h2>
<p class="ans">A head, a loss, a little compute, and an explanation I do not have yet.</p>
{table([('What comes with it', 'What I measured'),
  ('It needs the length head and its loss', 'Variable lengths without the loss solve about the same as the fixed stride', 'mid'),
  ('The head does not choose lengths in these runs', 'At evaluation every action is set to 2 lower-level steps, and both models plan with 9, 12, 8 and 2 actions', 'mid'),
  ('The head still runs in planning', '0.3% to 0.8% more compute per plan', 'mid'),
  ('It helps only where plans stop short', 'Push-T −2.2 and Cube +6.7 are inside the noise', 'mid'),
  ('Why it helps is not known', 'The length is encoded, 0.95 to 1.00 against 0.35 to 0.46, but moving an action along that direction does not lengthen the imagined move', 'bad'),
  ('Lengths and loss are not separated on the tasks', 'Models with variable lengths and no loss are not logged yet', 'bad'),
  ('It does not help on DROID', 'Error 0.170 to 0.179, skill 0.402 to 0.369, inside the seed spread', 'bad')], w1='36%')}
<aside>Row 1: against the fixed stride, variable lengths with the loss gain 29.1 and 18.7 points in AntMaze and FourRoom; against variable lengths without the loss they gain 20.7 and 21.7, so the loss carries the gain. Row 2: the evaluations set the length of every top-level action to 2 lower-level steps for every model, and the first plan has 9 top-level actions in AntMaze, 12 in FourRoom, 8 in Push-T and 2 in Cube, the same for the fixed-stride model. So the fixed-stride model’s shortfall is not a shorter plan; for the same plan size it imagines covering less ground. Row 3: a model with variable lengths calls the length head and a small length embedding at each imagined step, also when the length is set by hand: 0.7, 0.8, 0.3 and 0.3 percent of a planning step once the backward pass is counted. Row 4: the first plan’s shortfall at the fixed stride is 69, 59, 5 and 1 percent, and the gains are 29.1, 18.7, minus 2.2 and 6.7 points; one model can differ by up to 12 points between two evaluations. Row 5: how often a 15-nearest-neighbour read-out recovers the segment length from the top-level action, with and without the loss; chance is 0.33. Row 6: the reach logs for models with variable lengths and no loss are queued for AntMaze. If their plans also reach the goal, training on variable lengths explains the fix and the loss does not. Row 7: DROID is open-loop planning on 16 clips; error is the position error of the planned path and skill is the path score, fixed stride against variable lengths with the length loss, 3 training seeds by 3 planner seeds. I have not checked whether DROID plans stop short.</aside>
</section>
''')
put(L, 'todo', '''<section id="todo" class="light">
<p class="eyebrow">NEXT</p>
<h2>To Do</h2>
<div class="cols">
<div class="col">
<p class="when">THINGS I AM WAITING ON</p>
<ul class="pts">
<li>Reach on real tasks for models with variable lengths and no length loss (queued).</li>
</ul>
</div>
<div class="col">
<p class="when">NEXT DIRECTIONS</p>
<ul class="pts">
<li>The length loss against a control loss with no link to length.</li>
<li>Check whether DROID plans stop short.</li>
<li>Perturb the plan length in planning, with the model fixed.</li>
<li>A loss on the first plan’s shortfall.</li>
</ul>
</div>
</div>
<div class="spacer"></div>
<aside>Waiting: the reach logs separate variable lengths from the length loss. If plans of models without the loss also reach the goal, training on variable lengths explains the fix. Next directions. One: a control loss of the same size that asks the head to read something unrelated to length, to test whether the gain is from the length or from any auxiliary loss. Two: on DROID the length loss does not help, and it should only help where plans stop short, so measure the first plan’s shortfall there. Three: cut the plan short at planning time, or lengthen it, with the model fixed; if tasks then fail or recover, under-reach causes failure. Four: train with a loss on the first plan’s shortfall directly, and see if success rises without variable lengths.</aside>
</section>
''')
ORDER_L = ['cover', 'plan', 'abstr', 'pe', 'thesis', 'prob3', 'fix', 'short', 'evid', 'div4', 'shift', 'head', 'lenaxis', 'reach', 'sum3', 'baggage', 'todo', 'divapp', 'why', 'audit']
dj = dict(base); dj['createdOnFiles'] = {'v': 1, 'at': '2026-11-30T22:10:00Z'}; dj['title'] = 'Variable lengths and the length loss: what they fix and what comes with them'; dj['cover'] = 'cover'; dj['order'] = ORDER_L
dj['sections'] = {'p1': {'description': 'The problem: plans that stop short of a far goal, and variable lengths with the length loss as the proposal.', 'start': 'cover'},
                  'p5': {'description': 'The evidence: where reach is a problem, what the length head does, and whether plans then reach the goal.', 'start': 'div4'},
                  'p6': {'description': 'What comes with variable lengths, and next steps.', 'start': 'baggage'},
                  'p7': {'description': 'Appendix: supporting slides.', 'start': 'divapp'}}
json.dump(dj, open(f'{L}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
assert sorted(ORDER_L) == sorted(f[:-5] for f in os.listdir(f'{L}/slides')), set(ORDER_L) ^ set(f[:-5] for f in os.listdir(f'{L}/slides'))
for nm, d in (('R', R), ('L', L)):
    ids = sorted({m for f in os.listdir(f'{d}/slides') for m in re.findall(r'/_blob/([0-9a-f]{32})', open(f'{d}/slides/{f}').read())})
    json.dump(ids, open(f'{d}/../blob_ids.json', 'w')); print(nm, len(os.listdir(f'{d}/slides')), 'slides,', len(ids), 'blob ids')
