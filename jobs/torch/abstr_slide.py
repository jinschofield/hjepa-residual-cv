import json, os
S = os.environ["DECK"]
INK = '#14213D'; MUT = '#5A6680'; TEAL = '#0E7C70'; RED = '#B4360B'; PAN = '#E9E4D8'; WH = '#FBFAF6'
F = 'font-family="Inter, Arial, sans-serif"'

def box(x, y, w, h, fill, stroke=None, dash=False):
    st = (f' stroke="{stroke}" stroke-width="3"' + (' stroke-dasharray="10 8"' if dash else '')) if stroke else ''
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}"{st}/>'

def txt(x, y, s, size=24, fill=INK, w=400, anchor='middle'):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{anchor}">{s}</text>'

def arrow(x1, x2, y, c):
    return f'<line x1="{x1}" y1="{y}" x2="{x2 - 14}" y2="{y}" stroke="{c}" stroke-width="4"/><polygon points="{x2},{y} {x2 - 14},{y - 8} {x2 - 14},{y + 8}" fill="{c}"/>'

o = []
for x, s in [(330, 'THE PLANNER CHOOSES'), (832, 'WHO ANSWERS'), (1334, 'WHAT COMES BACK')]:
    o.append(txt(x, 24, s, 20, MUT, 600))
rows = [
    (48, 'LEVEL 2', 'A macro-action', '4 learned numbers', 'The world model only', 'An imagined, compressed state', 'never executed, never checked', RED, True),
    (190, 'LEVEL 1', 'A real action', 'a motor command', 'The environment', 'A real observation', 'checked at every step', TEAL, False),
]
for y, lv, a1, a2, mid, r1, r2, c, dash in rows:
    o.append(txt(0, y + 64, lv, 22, c, 700, 'start'))
    o.append(box(110, y, 440, 112, PAN)); o.append(txt(330, y + 50, a1, 28, INK, 700)); o.append(txt(330, y + 84, a2, 20, MUT, 500))
    o.append(arrow(560, 652, y + 56, c))
    o.append(box(662, y, 340, 112, WH, c, dash)); o.append(txt(832, y + 66, mid, 28, c, 700))
    o.append(arrow(1012, 1104, y + 56, c))
    o.append(box(1114, y, 440, 112, PAN)); o.append(txt(1334, y + 50, r1, 28, INK, 700)); o.append(txt(1334, y + 84, r2, 20, c, 600))
aria = ('Two rows. Level 2, on top: the planner chooses a macro-action, 4 learned numbers; only the world model answers; an imagined, compressed state comes back, never executed and never checked. '
        'Level 1, below: the planner chooses a real action, a motor command; the environment answers; a real observation comes back, checked at every step.')
svg = f'<svg role="img" aria-label="{aria}" width="1664" height="312" viewBox="0 0 1664 312" {F}>' + ''.join(o) + '</svg>'
TILE = 'flex:none; width:330px; display:flex; flex-direction:column; gap:4px; padding:18px 26px; border-radius:16px; background:#E9E4D8'
html = f'''<section id="abstr" class="light">
<div class="seedkey"><p class="chip s1">1 training seed</p></div>
<p class="eyebrow">THE SETTING · WHY THE WORLD MODEL MATTERS SO MUCH</p>
<h2>Why does a hierarchy lean so hard on its world model?</h2>
<p class="ans">Its top level is never checked against the environment.</p>
{svg}
<div style="display:flex; flex-direction:row; gap:28px; align-items:center">
<div style="{TILE}"><p style="font-family:'Space Grotesk', Arial, sans-serif; font-size:52px; font-weight:600; line-height:1; color:#14213D">44–53%</p><p style="font-size:22px; line-height:1.3; color:#3A4660">of the way to a level-2 waypoint is left</p></div>
<div style="{TILE}"><p style="font-family:'Space Grotesk', Arial, sans-serif; font-size:52px; font-weight:600; line-height:1; color:#B4360B">74%</p><p style="font-size:22px; line-height:1.3; color:#3A4660">of the way to a level-3 waypoint is left</p></div>
<p class="plain" style="flex:1; min-width:0; font-size:28px">AntMaze, after the agent acts. The higher the level that sets the waypoint, the less of it is reached.</p>
</div>
<aside>At level 1 an action is a real command, and after it is executed the environment returns a real observation, so every prediction is checked. At level 2 the action is a macro-action: 4 numbers that an encoder learns from a short run of level-1 actions, 2 of them at H-JEPA's fixed stride. The state is a compressed latent of the observation. The top-level plan is never executed; only its first waypoint is handed down as a subgoal. So the only judge of a macro-action is the model's own prediction. Three consequences, one per failure on the next slides: a macro-action is a learned code with no list of valid ones; a top-level state is a compressed latent, so a waypoint has no check that a real state is there; and a macro-action is never executed, so the environment never says how far it goes. The two numbers: on the AntMaze evaluation tasks, the distance from the agent's state to the previous top waypoint, when it next plans, over the distance that waypoint was from the agent when it was set. Level 2: three models whose top level is level 2, 0.44, 0.49 and 0.53. Level 3: two models with a third level on top, 0.74 and 0.74. These are older runs, one training seed and one planner seed each, in one environment, and a level-3 waypoint is also further away. A second measure does not grow with the level: in one 3-level model the chosen actions are 22 times the data's spacing from the data at level 2 and 25 times at level 3. And the 3-level model solved more tasks than the fixed-stride 2-level model, 56 against 38 percent. So the support is partial. I have not measured a level-1 planner the same way.</aside>
</section>
'''
open(f'{S}/slides/abstr.html', 'w').write(html)
d = json.load(open(f'{S}/deck.json')); o2 = [x for x in d['order'] if x != 'abstr']; o2.insert(o2.index('plan') + 1, 'abstr'); d['order'] = o2
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(o2[:6], len(o2))
