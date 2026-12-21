import json, os, re
S = os.environ["DECK"]
E4 = ['AntMaze', 'FourRoom', 'Push-T', 'Cube']

def table(head, rows):
    th = ''.join(f'<th{" class=\"n\"" if i in (1, 2) else ""} style="{w}">{h}</th>' for i, (h, w) in enumerate(head))
    tr = ''
    for r in rows:
        tr += f'<tr><td><b>{r[0]}</b></td><td class="n">{r[1]}</td><td class="n">{r[2]}</td><td class="{r[4]}" style="padding-left:48px">{r[3]}</td></tr>'
    return f'<table class="t"><tr class="h">{th}</tr>{tr}</table>'

def slide(sid, eyebrow, h2, ans, body, note, aside, chips='<p class="chip sm">H-JEPA, fixed stride</p>'):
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

RULE = ('The rule for a problem area, the same in all three parts: (1) the measure is clearly worse than for real data, and (2) it matters for success, '
        'meaning a failed task has the worse value at least 70 percent of the time, or the measure explains at least 0.2 of success across models. '
        'Column 2 is for H-JEPA\'s fixed-stride model. Column 3 compares failed and solved tasks across all logged models, each measure standardised within its model; 50 percent means no link. '
        'A hard task could cause both the measure and the failure, so column 3 shows that they go together. ')
HA = [('Environment', 'width:18%'), ('', 'width:27%'), ('', 'width:27%'), ('Problem area?', 'padding-left:48px')]

def head(c2, c3):
    return [HA[0], (c2, HA[1][1]), (c3, HA[2][1]), HA[3]]

out = {}
# ---------------- Part 1: unrealistic waypoints
out['p1a'] = slide('p1a', 'PART 1 · UNREALISTIC WAYPOINTS · WHERE IT IS A PROBLEM', 'Where are unrealistic waypoints a problem?',
    'In all four. The waypoints are off the real path everywhere, and where they are missed, tasks fail.',
    table(head('Waypoints off the real path: planner (real actions)', 'A failed task misses its waypoints more'),
          [('AntMaze', '0.77 (0.44)', '89%', 'Yes', 'hi'), ('FourRoom', '1.15 (0.14)', '71%', 'Yes', 'hi'),
           ('Push-T', '0.43 (0.15)', '83%', 'Yes', 'hi'), ('Cube', '0.62 (0.15)', '62% *', 'Yes', 'hi')]),
    'Column 2 is W in real moves: how far the planner’s waypoints are from where a real trip went, with the real actions in brackets. Column 3: 50% would mean no link. * Cube also passes across models: W explains 0.49 of success there.',
    RULE + 'Column 2: W at 4 steps on held-out training trips, mean of 3 training seeds. Cube passes the rule through the second test: across its 70 models W explains 0.49 of success with each model family held out. FourRoom passes at 71 percent, close to the line; across models W explains nothing there.')
# ---------------- Part 2: unrealistic actions
out['p2a'] = slide('p2a', 'PART 2 · UNREALISTIC ACTIONS · WHERE IT IS A PROBLEM', 'Where are unrealistic actions a problem?',
    'In AntMaze and FourRoom. The actions are far from the data in all four, but only in navigation do the failed tasks use the further ones.',
    table(head('Chosen action’s distance from the data (real action: 1×)', 'A failed task uses the further actions'),
          [('AntMaze', '26×', '92%', 'Yes', 'hi'), ('FourRoom', '24×', '89%', 'Yes', 'hi'),
           ('Push-T', '20×', '56%', 'No. It does not matter here', 'mid'), ('Cube', '17×', '52%', 'No. It does not matter here', 'mid')]),
    'Column 2 is the distance from the planner’s chosen action to the nearest training action, in units of the training actions’ own spacing. Column 3: 50% would mean no link.',
    RULE + 'Column 2: medians over the plans of the evaluation tasks, training seed 42. Across models the distance of the chosen actions from the data explains nothing in any environment: minus 0.08, 0.00, minus 0.04 and minus 0.06. So the link in navigation is between tasks, not between models.')
out['p2b'] = slide('p2b', 'PART 2 · UNREALISTIC ACTIONS · THE FIX', 'How does the residual fix it?',
    'It takes power from actions far outside the data, and success rises in both problem areas.',
    table(head('Imagined move for a far action, with the residual over without', 'Tasks solved, without → with the residual'),
          [('AntMaze', '0.79', '35.1 → 49.1', '+14.0 points', 'hi'), ('FourRoom', '0.41', '88.7 → 100', '+11.3 points', 'hi')]).replace('Problem area?', 'Gain'),
    'A far action is a real one pushed 4 times further from the average action. For a real action the ratio is 1.00: the residual leaves it alone. One limit: the planner’s own actions are only 1.1 to 1.3 times further out, where the residual changes little.',
    'The residual predicts the change in state and adds it to the current state. The ratio is the median imagined move of models with the residual over that of the same models without it, 3 training seeds, on validation data. In Push-T and Cube the ratio is 0.57 and 0.75, and success rises there too, 39.3 to 47.6 and 43.1 to 56.0; those are not problem areas for actions, and the gain there fits part 1. Success is the mean of 3 training seeds by 3 planner seeds; the FourRoom pair has variable lengths with the length loss in both models. What is not shown: that this is why success rises in navigation. A training penalty that removes the power of far actions directly helps FourRoom by 28.7 points and hurts AntMaze by 14.0. The full curve against the push and the earlier slides of this part are in the appendix.',
    chips='<p class="chip s3">3 training seeds</p>')
# ---------------- Part 3: unknown reach
out['p3a'] = slide('p3a', 'PART 3 · UNKNOWN REACH · WHERE IT IS A PROBLEM', 'Where is reach a problem?',
    'In AntMaze and FourRoom. There the first plan stops far short of the goal, and shorter plans go with failed tasks.',
    table(head('First plan stops short of the goal by', 'A failed task has the shorter plan'),
          [('AntMaze', '69%', '70%', 'Yes', 'hi'), ('FourRoom', '59%', '78%', 'Yes', 'hi'),
           ('Push-T', '5%', '78%', 'No. Plans already reach', 'mid'), ('Cube', '1%', '51%', 'No. Plans already reach', 'mid')]),
    'Column 2 is the share of the distance to the goal that the first plan leaves uncovered, in imagination. The navigation tasks also need moves 2.3 and 1.7 times larger than the training data holds.',
    RULE + 'Column 2: at the first planning call of each task, the imagined distance from the end of the plan to the goal over the distance from the start to the goal, median over tasks, training seed 42. Push-T fails the first test, since its plans reach; its 78 percent comes from a few tasks whose plans stop short. The typical move in the evaluation tasks over the typical move in training is 2.3 in AntMaze, 1.7 in FourRoom, 1.1 in Push-T and about 1.0 in Cube.')
out['p3b'] = slide('p3b', 'PART 3 · UNKNOWN REACH · THE FIX', 'How does the length loss fix it?',
    'The action learns its length, the first plan reaches the goal, and success rises in both problem areas.',
    table(head('First plan stops short by, fixed stride → with the length loss', 'Tasks solved, fixed stride → with the length loss'),
          [('AntMaze', '69% → 1%', '35.1 → 64.2', '+29.1 points', 'hi'), ('FourRoom', '59% → 1%', '70.0 → 88.7', '+18.7 points', 'hi')]).replace('Problem area?', 'Gain'),
    'The model trains on segments of length 1 to 3, and a small loss makes the action carry its length. Without the loss the length is read from the action at chance; with it, almost always. Where reach is no problem the change costs nothing: Push-T −2.2 and Cube +6.7.',
    'Variable lengths with the length loss against the fixed stride, mean of 3 training seeds by 3 planner seeds. The shortfall with the length loss is the mean of 3 models at planner seed 42; in Push-T and Cube it is 7 and 0 percent. Against the same variable lengths without the loss the gain is 20.7 and 21.7 points, so the gain needs the loss. The length is read from the action 1.00 and 1.00 of the time with the loss and 0.46 and 0.35 without. Not yet shown: models with variable lengths and no loss are not logged on the tasks, so the shortfall cannot yet separate the lengths from the loss. Moving an action along its length axis does not by itself make the model imagine a longer move. The earlier slides of this part are in the appendix.',
    chips='<p class="chip s3">3 training seeds</p>')
for k, v in out.items(): open(f'{S}/slides/{k}.html', 'w').write(v)

# Part 1 fix = the existing residual slide, retitled
s = open(f'{S}/slides/resid.html').read()
m = re.search(r'<p class="eyebrow">.*?</p>', s); s = s[:m.start()] + '<p class="eyebrow">PART 1 · UNREALISTIC WAYPOINTS · THE FIX</p>' + s[m.end():]
m = re.search(r'<h2>.*?</h2>', s); s = s[:m.start()] + '<h2>How does the residual fix it?</h2>' + s[m.end():]
m = re.search(r'<p class="ans">.*?</p>', s, re.S); s = s[:m.start()] + '<p class="ans">Waypoints move closer to the real path in all four, and success rises in all four.</p>' + s[m.end():]
open(f'{S}/slides/resid.html', 'w').write(s)
# dividers
for f, e, h in [('div3', 'PART 1 OF 3', 'Unrealistic waypoints'), ('divact', 'PART 2 OF 3', 'Unrealistic actions'), ('div4', 'PART 3 OF 3', 'Unknown reach')]:
    s = open(f'{S}/slides/{f}.html').read()
    m = re.search(r'<p class="eyebrow">.*?</p>', s); s = s[:m.start()] + f'<p class="eyebrow">{e}</p>' + s[m.end():]
    m = re.search(r'<h1>.*?</h1>', s); s = s[:m.start()] + f'<h1>{h}</h1>' + s[m.end():]
    open(f'{S}/slides/{f}.html', 'w').write(s)
# order
d = json.load(open(f'{S}/deck.json')); o = d['order']
main = ['div3', 'check', 'p1a', 'resid', 'divact', 'p2a', 'p2b', 'div4', 'p3a', 'p3b']
toapp = ['where', 'flat', 'far', 'freeze', 'actwhere', 'actexp', 'actresp', 'act', 'fronts', 'shift', 'head', 'lenaxis', 'reach']
o = [x for x in o if x not in main + toapp]
i = o.index('div5'); o[i:i] = main
j = o.index('divapp') + 1; o[j:j] = toapp
d['order'] = o; json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(o[:o.index('divapp') + 1], len(o))
