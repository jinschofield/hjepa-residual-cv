import json, os, math
S = os.environ["DECK"]
INK = '#E8EEF4'; SOFT = '#C9D6E3'; GREY = '#93A6BC'; AX = '#5A6E88'; TEAL = '#5FD4C4'; AMB = '#F2B544'
# planning compute per top-level plan (thousand GFLOPs), tasks solved (%)
DATA = [('AntMaze', 10.5, 35.2, 35.1, 69.8), ('FourRoom', 6.5, 34.7, 70.0, 100.0), ('Push-T', 10.1, 34.7, 39.3, 45.6), ('Cube', 2.5, 34.7, 43.1, 64.0)]
W, H = 416, 430; L, R, T, B = 74, 16, 30, 86; pw, ph = W - L - R, H - T - B
X = lambda v: L + pw * (math.log10(v) - math.log10(1.5)) / (math.log10(60) - math.log10(1.5))
Y = lambda v: T + ph * (1 - v / 105)
panels = []
for k, (env, hj, idw, s0, s1) in enumerate(DATA):
    o = []
    for t in [25, 50, 75, 100]:
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(t):.0f}" y2="{Y(t):.0f}" stroke="{AX}" stroke-width="1" stroke-dasharray="3 6"/>')
        o.append(f'<text x="{L - 10}" y="{Y(t) + 7:.0f}" font-size="21" fill="{GREY}" text-anchor="end">{t}</text>')
    o.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T + ph}" stroke="{GREY}" stroke-width="2"/><line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="{GREY}" stroke-width="2"/>')
    for t in [2, 5, 10, 20, 50]:
        o.append(f'<text x="{X(t):.0f}" y="{T + ph + 28}" font-size="21" fill="{GREY}" text-anchor="middle">{t}</text><line x1="{X(t):.0f}" x2="{X(t):.0f}" y1="{T + ph}" y2="{T + ph + 7}" stroke="{GREY}" stroke-width="2"/>')
    # ID-WM: compute only
    o.append(f'<line x1="{X(idw):.0f}" y1="{T}" x2="{X(idw):.0f}" y2="{T + ph}" stroke="{AMB}" stroke-width="3" stroke-dasharray="10 8"/>')
    o.append(f'<text x="{X(idw) - 8:.0f}" y="{T + ph - 12}" font-size="19" font-weight="600" fill="{AMB}" text-anchor="end">ID-WM</text>')
    # vanilla -> ours at the same compute
    o.append(f'<line x1="{X(hj):.0f}" y1="{Y(s0) - 12:.0f}" x2="{X(hj):.0f}" y2="{Y(s1) + 22:.0f}" stroke="{TEAL}" stroke-width="4"/><polygon points="{X(hj):.0f},{Y(s1) + 12:.0f} {X(hj) - 9:.0f},{Y(s1) + 26:.0f} {X(hj) + 9:.0f},{Y(s1) + 26:.0f}" fill="{TEAL}"/>')
    o.append(f'<circle cx="{X(hj):.0f}" cy="{Y(s0):.0f}" r="11" fill="{GREY}" stroke="#0F1B2D" stroke-width="2"/><circle cx="{X(hj):.0f}" cy="{Y(s1):.0f}" r="12" fill="{TEAL}" stroke="#0F1B2D" stroke-width="2"/>')
    side = 1 if X(hj) < L + pw * 0.5 else -1; anc = 'start' if side > 0 else 'end'
    off = 10 if (Y(s0) - Y(s1)) < 30 else 0
    o.append(f'<text x="{X(hj) + side * 20:.0f}" y="{Y(s1) + 8 - off:.0f}" font-size="22" font-weight="700" fill="{TEAL}" text-anchor="{anc}">{s1:.1f}</text><text x="{X(hj) + side * 20:.0f}" y="{Y(s0) + 8 + off:.0f}" font-size="22" font-weight="600" fill="{GREY}" text-anchor="{anc}">{s0:.1f}</text>')
    o.append(f'<text x="{L + pw / 2:.0f}" y="{H - 30}" font-size="22" font-weight="600" fill="{INK}" text-anchor="middle">{env}</text>')
    o.append(f'<text x="{L + pw / 2:.0f}" y="{H - 6}" font-size="18" fill="{SOFT}" text-anchor="middle">thousand GFLOPs per plan</text>')
    if k == 0:
        o.append(f'<text x="18" y="{T + ph / 2:.0f}" font-size="21" fill="{SOFT}" text-anchor="middle" transform="rotate(-90 18 {T + ph / 2:.0f})">Tasks solved (%)</text>')
    aria = (f'{env}: plain H-JEPA solves {s0} percent and this work {s1} percent, both at {hj} thousand GFLOPs per top-level plan. ID-WM needs {idw} thousand GFLOPs per plan; its success on this task is not measured.')
    panels.append(f'<svg role="img" aria-label="{aria}" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, Arial, sans-serif" style="display:block; flex:none">' + ''.join(o) + '</svg>')
leg = (f'<div style="display:flex; flex-direction:row; gap:44px; align-items:center; font-size:24px; color:{SOFT}">'
       f'<p><span style="display:inline-block; width:20px; height:20px; border-radius:10px; background:{GREY}; margin-right:10px"></span>Plain H-JEPA</p>'
       f'<p><span style="display:inline-block; width:20px; height:20px; border-radius:10px; background:{TEAL}; margin-right:10px"></span>This work: residual, frozen lower level, length loss</p>'
       f'<p><span style="display:inline-block; width:26px; height:0; border-top:3px dashed {AMB}; margin-right:10px; vertical-align:middle"></span>ID-WM’s planning compute</p></div>')
html = f'''<section id="cost" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">THE PROPOSAL · SUCCESS FOR THE COMPUTE</p>
<h2>Does the gain cost planning compute?</h2>
<p class="ans">No. Success rises at the same compute as H-JEPA, which is 3 to 14 times less than ID-WM needs.</p>
{leg}
<div style="display:flex; flex-direction:row; gap:0px">{''.join(panels)}</div>
<p class="note">Each arrow is the same planner at the same compute: only the trained model changes. ID-WM is shown by its compute alone. Its success on these four tasks is not measured, because no code is released and its paper uses other environments.</p>
<aside>Across: the compute of one top-level plan, in thousand GFLOPs, on a log scale. H-JEPA and this work: 200 candidates times 90 optimiser steps times the horizon, with the backward pass counted as twice a forward pass, and a predictor of 0.010 to 0.023 GFLOPs per call; horizons are 9, 12, 8 and 2. None of the three changes adds a network call in planning. ID-WM: from the paper's search settings, 300 samples times 30 rounds times 5 subgoals, with a denoiser that I re-implemented at 0.077 GFLOPs per call and 10 sampling steps, which is a low estimate; at 50 steps it is about 5 times more. The paper's own measurement is 53 seconds per goal against 17 for a deterministic world model. Up: tasks solved, mean of 3 training seeds by 3 planner seeds, 50 tasks each. Plain H-JEPA is the fixed-stride top level on the frozen lower level. Training compute is not on this figure: the three changes add no measurable training cost, and I have not measured ID-WM's. My own test of ID-WM-style waypoints inside H-JEPA's state space, on November 21, solved 0 to 2 percent in AntMaze and 18 to 28 in Push-T; that is my code and not the authors' system, so it is not plotted.</aside>
</section>
'''
open(f'{S}/slides/cost.html', 'w').write(html)
d = json.load(open(f'{S}/deck.json')); o2 = [x for x in d['order'] if x != 'cost']; o2.insert(o2.index('best') + 1, 'cost'); d['order'] = o2
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(o2[9:16], len(o2))
