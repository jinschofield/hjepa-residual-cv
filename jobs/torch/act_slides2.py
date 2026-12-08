import json, re, os
S = os.environ["DECK"]
D = json.load(open('/scratch/js16012/tmp/bypass/act_build.json'))
W2 = json.load(open('/scratch/js16012/tmp/bypass/act_where2.json'))
E = ['ant', 'fourroom', 'pusht', 'cube']
NM = {'ant': 'AntMaze', 'fourroom': 'FourRoom', 'pusht': 'Push-T', 'cube': 'Cube'}
sg = lambda v: ('+' if v > 0 else ('−' if v < 0 else '')) + f'{abs(v):.2f}'
NW = sum(W2[e]['m4']['n'] for e in E)

def row(lab, vals, cls=''):
    return f'<tr><td>{lab}</td>' + ''.join(f'<td class="n {cls}">{v}</td>' for v in vals) + '</tr>'
head = '<table class="t sm"><tr class="h"><th style="width:52%"></th>' + ''.join(f'<th class="n">{NM[e]}</th>' for e in E) + '</tr>'

# 1. where is it a problem
t = head
t += row('On the tasks: distance of the chosen action to the nearest training action', ['26×', '24×', '20×', '17×'], 'bad')
t += row('The same for a real action', ['1×'] * 4)
t += row('On held-out trips, across models: the typical model', [f"{W2[e]['m4']['p'][1]:.0f}×" for e in E], 'bad')
t += row('Models differ by', [f"{W2[e]['m4']['differ']:.1f}×" for e in E], 'hi')
t += row('Coordinates at the edge of the range: planner’s actions', ['50%', '44%', '46%', '50%'], 'bad')
t += row('Coordinates at the edge of the range: real actions', [f"{round(100 * D[e]['real_sat'])}%" for e in E]) + '</table>'
A = f'''<section id="actwhere" class="dense">
<div class="seedkey"><p class="chip sm">{NW} models</p></div>
<p class="eyebrow">UNREALISTIC ACTIONS · WHERE IT IS A PROBLEM</p>
<h2>Where are the planner’s actions unrealistic?</h2>
<p class="ans">Everywhere. In all four the chosen actions are far from the data, and models differ by more than 2 times.</p>
{t}
<div class="spacer"></div>
<p class="note">So no environment is ruled out here: all four are problem areas. The actions are not larger than real ones. They sit at the edges of the range, in combinations the data does not have.</p>
<aside>The rule for a problem area, the same as for realistic plans: the planner is clearly worse than the real data, and models differ enough for the measure to tell them apart, here by at least 1.5 times between the 10th and 90th percentile. Rows 1, 2, 5 and 6 are for H-JEPA's fixed-stride model on the evaluation tasks, training seed 42, medians over plans; distance is to the nearest training action, in units of the training actions' own spacing. Rows 3 and 4 are for every evaluated model with success of at least 15, {W2['ant']['m4']['n']}, {W2['fourroom']['m4']['n']}, {W2['pusht']['m4']['n']} and {W2['cube']['m4']['n']}: the same distance for the actions the planner's search picks on held-out training trips of 4 steps. The 10th to 90th percentile across models is {W2['ant']['m4']['p'][0]:.0f} to {W2['ant']['m4']['p'][2]:.0f}, {W2['fourroom']['m4']['p'][0]:.0f} to {W2['fourroom']['m4']['p'][2]:.0f}, {W2['pusht']['m4']['p'][0]:.0f} to {W2['pusht']['m4']['p'][2]:.0f} and {W2['cube']['m4']['p'][0]:.0f} to {W2['cube']['m4']['p'][2]:.0f}. The chosen actions are 1.27, 1.09, 1.13 and 1.23 times as far from the average action as real actions are, so they are not much larger. The planner searches inside a box that holds 96 percent of each action coordinate.</aside>
</section>
'''
open(f'{S}/slides/actwhere.html', 'w').write(A)

# 2. in those places, does it explain success
t = head
t += row('Across models: success explained (R²)', [sg(W2[e]['m4']['lofo']) for e in E], 'bad')
t += row('Across models: rank correlation with success', [sg(W2[e]['m4']['rho']) for e in E])
t += '<tr><td>Across tasks of one model: a failed task has the further actions</td><td class="n hi">92%</td><td class="n hi">89%</td><td class="n">56%</td><td class="n">52%</td></tr></table>'
B = f'''<section id="actexp" class="dense">
<div class="seedkey"><p class="chip sm">{NW} models</p></div>
<p class="eyebrow">UNREALISTIC ACTIONS · DOES IT EXPLAIN SUCCESS</p>
<h2>In those places, do unrealistic actions explain success?</h2>
<p class="ans">Across tasks in navigation, yes. Across models, no, in all four.</p>
{t}
<div class="spacer"></div>
<p class="note">A model whose planner strays further from the data does not solve fewer tasks. Inside one model, the navigation tasks it fails are the ones where it strays further. In the last row 50% means no link.</p>
<aside>Rows 1 and 2: across the models of an environment, the distance of the planner's chosen actions from the data, on held-out trips of 4 steps, against success. R squared is from a line fitted with all seeds of a model held out together; 0 is no better than guessing the average. With 2-step plans it is {sg(W2['ant']['m2']['lofo'])}, {sg(W2['fourroom']['m2']['lofo'])}, {sg(W2['pusht']['m2']['lofo'])} and {sg(W2['cube']['m2']['lofo'])}, with rank correlations {sg(W2['ant']['m2']['rho'])}, {sg(W2['fourroom']['m2']['rho'])}, {sg(W2['pusht']['m2']['rho'])} and {sg(W2['cube']['m2']['rho'])}. Row 3: on the evaluation tasks, across the 9, 7, 12 and 9 logged models with each measure standardised within its model, how often a failed task has a larger distance than a solved task. For the fixed-stride model alone it is 98, 94, 45 and 53 percent. A hard task could cause both the distance and the failure, so row 3 shows that they go together.</aside>
</section>
'''
open(f'{S}/slides/actexp.html', 'w').write(B)

# 3. the model's response (push-size chart built by act_slides.py as actexp) -> actresp
s = open(f'{S}/slides/_actresp_src.html').read()
s = s.replace('<section id="actexp"', '<section id="actresp"').replace('UNREALISTIC ACTIONS · DOES IT EXPLAIN SUCCESS', 'UNREALISTIC ACTIONS · THE MODEL’S RESPONSE')
s = s.replace('<h2>Does the model’s response to such actions explain success?</h2>', '<h2>Is the model’s response to such actions the issue?</h2>')
open(f'{S}/slides/actresp.html', 'w').write(s); os.remove(f'{S}/slides/_actresp_src.html')

# 4. slide 22: numbers only in problem areas
def cell(v, ok):
    return f'<td class="n {"hi" if (ok and v >= 0.2) else ("mid" if ok else "")}">{sg(v) if ok else "—"}</td>'
ord_r = [(-0.06, False), (-0.30, False), (0.04, False), (0.49, True)]
long_r = [(0.29, True), (-0.10, False), (0.08, True), (0.49, True)]
act_r = [(W2[e]['m4']['lofo'], True) for e in E]
t = '<table class="t"><tr class="h"><th style="width:44%">Measure</th>' + ''.join(f'<th class="n">{NM[e]}</th>' for e in E) + '</tr>'
t += '<tr><td>Realistic plans, ordinary trips</td>' + ''.join(cell(v, k) for v, k in ord_r) + '</tr>'
t += '<tr><td>Realistic plans, long trips</td>' + ''.join(cell(v, k) for v, k in long_r) + '</tr>'
t += '<tr><td>Unrealistic actions</td>' + ''.join(cell(v, k) for v, k in act_r) + '</tr></table>'
F = f'''<section id="fronts" class="dense">
<div class="seedkey"><p class="chip sm">301 models</p></div>
<p class="eyebrow">BOTH MEASURES · ONLY WHERE THEY ARE A PROBLEM</p>
<h2>Where it is a problem, does each measure explain success?</h2>
<p class="ans">Realistic plans do, in Cube and in AntMaze on long trips. Unrealistic actions do not, across models.</p>
{t}
<div class="spacer"></div>
<p class="note">Each number is the share of success explained on unseen models (R²). A dash marks a place that is not a problem area: there all models are alike on the measure, so it cannot tell them apart. Unrealistic actions are a problem area in all four.</p>
<aside>A problem area is one where the planner is clearly worse than the real data and the models differ on the measure by at least 1.5 times between the 10th and 90th percentile. Realistic plans, how much models differ: ordinary trips 1.27, 1.20, 1.31 and 1.94 times; long trips 2.10, 1.25, 1.58 and 1.75 times. The values behind the dashes are minus 0.06, minus 0.30 and plus 0.04 on ordinary trips in AntMaze, FourRoom and Push-T, and minus 0.10 on long trips in FourRoom. Unrealistic actions: the distance of the planner's chosen actions from the data differs by {W2['ant']['m4']['differ']:.1f}, {W2['fourroom']['m4']['differ']:.1f}, {W2['pusht']['m4']['differ']:.1f} and {W2['cube']['m4']['differ']:.1f} times across models. R squared is from a line fitted with all seeds of a model held out together, on every evaluated model with success of at least 15. The earlier version of this slide showed every environment, an average of three measures, and informed empowerment; those are in the appendix notes of the earlier deck.</aside>
</section>
'''
open(f'{S}/slides/fronts.html', 'w').write(F)

# act (residual) eyebrow, offdata stays in the appendix
d = json.load(open(f'{S}/deck.json'))
o = [x for x in d['order'] if x not in ('actwhere', 'actexp', 'actresp', 'act', 'fronts')]
i = o.index('divact') + 1; o[i:i] = ['actwhere', 'actexp', 'actresp', 'act', 'fronts']; d['order'] = o
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(o[17:26], o[-11:], len(o))
