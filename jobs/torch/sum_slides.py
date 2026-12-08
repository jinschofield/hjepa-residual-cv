import json, os
S = os.environ["DECK"]

def table(c2, c3, c4, rows):
    th = (f'<th style="width:16%">Environment</th><th class="n" style="width:24%">{c2}</th>'
          f'<th class="n" style="width:30%">{c3}</th><th style="padding-left:48px">{c4}</th>')
    tr = ''.join(f'<tr><td><b>{e}</b></td><td class="n">{a}</td><td class="n {cb}">{b}</td><td class="{cc}" style="padding-left:48px">{c}</td></tr>' for e, a, b, cb, c, cc in rows)
    return f'<table class="t"><tr class="h">{th}</tr>{tr}</table>'

def slide(sid, eyebrow, h2, ans, body, note, aside, chips):
    return f'''<section id="{sid}" class="dense">
<div class="seedkey">{chips}</div>
<p class="eyebrow">{eyebrow}</p>
<h2>{h2}</h2>
<p class="ans">{ans}</p>
{body}
<div class="spacer"></div>
<p class="note">{note}</p>
<aside>{aside}</aside>
</section>
'''
C3 = '<p class="chip s3">3 training seeds</p>'
out = {}
out['sum1'] = slide('sum1', 'REALISTIC PLANS · SUMMARY', 'Where plans are unrealistic, does the residual kick in?',
    'Yes, in all four. Plans are unrealistic in all four, the residual moves them closer, and success rises.',
    table('The unrealism: W with the planner’s actions (real actions)', 'With the residual, W goes', 'Tasks solved',
          [('AntMaze', '0.77 (0.44)', '0.77 to 0.68', 'hi', '+14.0 points', 'hi'), ('FourRoom', '1.15 (0.14)', '1.11 to 0.95', 'hi', '+11.3 points', 'hi'),
           ('Push-T', '0.43 (0.15)', '0.43 to 0.30', 'hi', '+8.3 points', 'hi'), ('Cube', '0.62 (0.15)', '0.62 to 0.39', 'hi', '+12.9 points', 'hi')]),
    'W is how far the planner’s waypoints are from where a real trip went, in real moves. Freezing the lower level acts the same way in Push-T: W goes from 0.55 to 0.40 and success rises 12.6 points.',
    'Column 2: the fixed-stride model, W at 4 steps on held-out training trips, with the planner\'s own actions and, in brackets, with the real actions. Column 3: the model without the residual and the same model with it, mean of 3 training seeds; in FourRoom both models have variable lengths with the length loss, which is why its starting value is 1.11. Column 4: the same pairs, mean of 3 training seeds by 3 planner seeds: 35.1 to 49.1, 88.7 to 100, 39.3 to 47.6 and 43.1 to 56.0. The residual does not bring W down to the real-action level, and with real actions it does not improve the rollout. What is not shown: that lower W is why success rises. Across models W explains success in Cube and in AntMaze on long trips only.', C3)
out['sum2'] = slide('sum2', 'UNREALISTIC ACTIONS · SUMMARY', 'Where actions are unrealistic, does the residual kick in?',
    'For far actions, yes, in all four. For the actions the planner picks, it changes little.',
    table('The unrealism: chosen action’s distance from the data', 'With the residual, a far action’s move goes', 'Tasks solved',
          [('AntMaze', '26×', '1.00 to 0.79', 'hi', '+14.0 points', 'hi'), ('FourRoom', '24×', '1.00 to 0.41', 'hi', '+11.3 points', 'hi'),
           ('Push-T', '20×', '1.00 to 0.57', 'hi', '+8.3 points', 'hi'), ('Cube', '17×', '1.00 to 0.75', 'hi', '+12.9 points', 'hi')]),
    'Column 3 is the imagined move for an action pushed 4 times beyond a real one, with the residual over without it. The planner’s own actions are only 1.1 to 1.3 times further out, and there the ratio stays near 1.00. So this fix is the least certain of the three.',
    'Column 2: the distance from the planner\'s chosen action to the nearest training action, in units of the training actions\' own spacing, fixed-stride model on the evaluation tasks. A real action is 1 times. Column 3: the median imagined move of models with the residual over that of the same models without it, 3 training seeds; at a real action the ratio is 1.00, 1.00, 1.08 and 1.03. For an action anywhere in the planner\'s search box the residual does not lower the imagined move. Failed tasks use the further actions in AntMaze and FourRoom, 92 and 89 percent of the time, and not in Push-T and Cube. A training penalty that removes the power of far actions directly helps FourRoom by 28.7 points and hurts AntMaze and Cube.', C3)
out['sum3'] = slide('sum3', 'GENERALIZATION · SUMMARY', 'Where plans stop short, does the length loss kick in?',
    'Yes, and only there. In navigation the plan now reaches the goal and success rises. Elsewhere little changes.',
    table('The problem: first plan stops short by', 'With the length loss it stops short by', 'Tasks solved',
          [('AntMaze', '69%', '69% to 1%', 'hi', '+29.1 points', 'hi'), ('FourRoom', '59%', '59% to 1%', 'hi', '+18.7 points', 'hi'),
           ('Push-T', '5%', '5% to 7%', 'mid', '−2.2 points', 'mid'), ('Cube', '1%', '1% to 0%', 'mid', '+6.7 points', 'mid')]),
    'Columns 2 and 3 are the share of the distance to the goal that the first plan leaves uncovered, in imagination. Where plans already reach, the length loss has nothing to fix.',
    'Column 2: the fixed-stride model at training seed 42, median over tasks at the first planning call. Column 3: the mean of 3 models with variable lengths and the length loss. Column 4: variable lengths with the length loss against the fixed stride, mean of 3 training seeds by 3 planner seeds: 35.1 to 64.2, 70.0 to 88.7, 39.3 to 37.1 and 43.1 to 49.8. One model can differ by up to 12 points between two evaluations, so Push-T and Cube are inside the noise. Not yet shown: models with variable lengths and no length loss are not logged on the tasks, so the shortfall cannot yet separate the lengths from the loss.', C3)
for k, v in out.items(): open(f'{S}/slides/{k}.html', 'w').write(v)
d = json.load(open(f'{S}/deck.json')); o = [x for x in d['order'] if x not in out]
o.insert(o.index('divact'), 'sum1'); o.insert(o.index('div4'), 'sum2'); o.insert(o.index('div5'), 'sum3'); d['order'] = o
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print([(i + 1, x) for i, x in enumerate(o) if x in ('freeze', 'sum1', 'divact', 'fronts', 'sum2', 'div4', 'reach', 'sum3', 'div5')], len(o))
