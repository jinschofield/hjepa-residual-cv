import json, os, re
S = os.environ["DECK"]
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'; RED = '#E88F8F'; AMB = '#F2B544'
D = json.load(open('/scratch/js16012/tmp/bypass/hinge.json')); B = json.load(open('/scratch/js16012/tmp/bypass/act_build.json'))
E = [('ant', 'AntMaze'), ('fourroom', 'FourRoom'), ('pusht', 'Push-T'), ('cube', 'Cube')]
real = [D[e]['fixed'][0] for e, _ in E]; far = [D[e]['fixed'][-1] for e, _ in E]; box = [B[e]['fixed']['box'] for e, _ in E]
W, H = 1664, 450; L, R, T, Bm = 110, 30, 56, 56; pw, ph = W - L - R, H - T - Bm
Y = lambda v: T + ph * (1 - v / 2.0)
o = []
for t in [0.5, 1.0, 1.5, 2.0]:
    one = (t == 1.0)
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{INK if one else AX}" stroke-width="{3 if one else 1}" stroke-dasharray="{"10 8" if one else "3 6"}"/><text x="{L - 12}" y="{Y(t) + 8:.0f}" font-size="24" fill="{GREY}" text-anchor="end">{t:.1f}</text>')
o.append(f'<text x="{L + 6}" y="{Y(1.0) - 10:.0f}" font-size="20" font-weight="600" fill="{INK}">a full real move</text>')
o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" stroke="{GREY}" stroke-width="2"/>')
o.append(f'<text x="30" y="{T + ph / 2:.0f}" font-size="24" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 30 {T + ph / 2:.0f})">Imagined move (real moves)</text>')
x = L
for name, c in [('A real action', GREY), ('An action anywhere in the planner’s range', RED), ('An action pushed 4 times beyond the data', AMB)]:
    o.append(f'<rect x="{x}" y="6" width="22" height="22" rx="4" fill="{c}"/><text x="{x + 32}" y="25" font-size="24" fill="{SOFT}">{name}</text>'); x += 32 + len(name) * 13.2 + 40
gw = pw / 4; bw = 96
for i, (e, nm) in enumerate(E):
    cx = L + gw * i + gw / 2
    for j, (v, c) in enumerate([(real[i], GREY), (box[i], RED), (far[i], AMB)]):
        bx = cx - 1.5 * bw - 6 + j * (bw + 6)
        o.append(f'<rect x="{bx:.0f}" y="{Y(v):.0f}" width="{bw}" height="{Y(0) - Y(v):.0f}" rx="5" fill="{c}"/><text x="{bx + bw / 2:.0f}" y="{Y(v) - 8:.0f}" font-size="24" font-weight="600" fill="{INK}" text-anchor="middle">{v:.2f}</text>')
    o.append(f'<text x="{cx:.0f}" y="{T + ph + 36}" font-size="24" fill="{SOFT}" text-anchor="middle">{nm}</text>')
aria = ('Grouped bars of how far the model imagines moving, in real moves, for three kinds of action. '
        + ' '.join(f'{nm}: real action {real[i]:.2f}, an action anywhere in the planner’s range {box[i]:.2f}, an action pushed 4 times beyond the data {far[i]:.2f}.' for i, (e, nm) in enumerate(E)))
svg = f'<svg role="img" aria-label="{aria}" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, Arial, sans-serif">' + ''.join(o) + '</svg>'
old = open(f'{S}/slides/actresp.html').read()
if 'id="actresp"' in old and 'Rank correlation' in old:   # keep the old chart for the appendix
    open(f'{S}/slides/actpush.html', 'w').write(old.replace('<section id="actresp"', '<section id="actpush"').replace('UNREALISTIC ACTIONS · THE MODEL’S RESPONSE', 'APPENDIX · UNREALISTIC ACTIONS · SUCCESS AGAINST PUSH SIZE'))
html = f'''<section id="actresp" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">UNREALISTIC ACTIONS · WHY IT IS A PROBLEM</p>
<h2>What does the model do with an unreal action?</h2>
<p class="ans">It treats it like a real one. It imagines a full-sized move, so the planner is free to use it.</p>
{svg}
<p class="note">The model has no way to say “I have not seen this action”. For an action the data never held, it still moves the imagined state by about as much as a real action does, and by more when the action is pushed further out.</p>
<aside>The imagined move is the median distance the model moves the state for an action, divided by the median size of a real move, on validation data, for H-JEPA's fixed-stride top level, mean of 3 training seeds. Grey: real actions taken from other segments. Red: an action drawn uniformly inside the box the planner searches in, which holds the 2nd to 98th percentile of each of the action's 4 numbers. Amber: a real action pushed 4 times further from the average action; the planner cannot reach these, since its search is clipped to the box. A model that was cautious about unfamiliar actions would show red and amber bars well below grey. This is why the planner's unusual actions are usable at all, and the next slide shows where using them goes with failure. Across models the relation between this imagined move and success depends on how far the action is pushed; that chart is in the appendix.</aside>
</section>
'''
open(f'{S}/slides/actresp.html', 'w').write(html)
d = json.load(open(f'{S}/deck.json')); o2 = d['order']
if 'actpush' not in o2 and os.path.exists(f'{S}/slides/actpush.html'): o2.insert(o2.index('divapp') + 1, 'actpush')
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(real, box, far, len(o2))
