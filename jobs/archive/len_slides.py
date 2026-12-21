import json, re, os
S = os.environ["DECK"]

def rep(p, pairs):
    s = open(p).read()
    for a, b in pairs:
        if a in s: s = s.replace(a, b)
    open(p, 'w').write(s)

def aside_of(p):
    return re.search(r'<aside>(.*?)</aside>', open(p).read(), re.S).group(1)

# 1. where is reach a problem (the tasks against the data)
rep(f'{S}/slides/shift.html', [
    ('<p class="eyebrow">GENERALIZATION · THE TASKS</p>', '<p class="eyebrow">GENERALIZATION · WHERE IT IS A PROBLEM</p>'),
    ('<h2>Do the evaluation tasks look like the training data?</h2>', '<h2>Where do the tasks ask for more than the data holds?</h2>'),
    ('<p class="ans">In manipulation, yes. In navigation, no.</p>', '<p class="ans">In AntMaze and FourRoom. Push-T and Cube tasks look like their data, so I rule them out here.</p>'),
    ('AntMaze trains on an ant that wanders and is tested on expert routes. Push-T and Cube train and test on expert data. The length head helps in exactly the two amber environments.',
     'At the fixed stride the first plan stops 69% and 59% short of the goal in AntMaze and FourRoom, against 5% and 1% in Push-T and Cube. So navigation is the problem area for reach.'),
])
s = open(f'{S}/slides/shift.html').read()
if 'AntMaze trains on an ant that wanders' not in s:
    s = s.replace('<aside>', '<aside>AntMaze trains on an ant that wanders and is tested on expert routes. Push-T and Cube train and test on expert data. The shortfall of the first plan is the imagined distance from the end of the plan to the goal over the distance from the start to the goal, median over tasks, for the fixed-stride model at training seed 42. ', 1)
open(f'{S}/slides/shift.html', 'w').write(s)

# 2. in the problem areas, does knowing the length explain success
ha = aside_of(f'{S}/slides/head.html')
if 'Push-T and Cube are not problem areas' not in ha:
    ha = 'Push-T and Cube are not problem areas for reach, so they are not shown. There the rank correlation is minus 0.81 and minus 0.52 over 7 models each, a gap of 3 to 6 points that is inside the evaluation noise. ' + ha
H = f'''<section id="head" class="dense">
<div class="seedkey"><p class="chip s3">3 training seeds</p></div>
<p class="eyebrow">GENERALIZATION · DOES IT EXPLAIN SUCCESS</p>
<h2>There, does knowing its length explain success?</h2>
<p class="ans">Yes, in both: R² is 0.59 in AntMaze and 0.90 in FourRoom.</p>
<div style="display:flex; flex-direction:row; gap:72px; justify-content:center"><img src="/_blob/bd0453f6fd811e9d5059b9e982969ed1" alt="AntMaze, 9 models, R squared 0.59. Models without the length loss read the length 0.39 to 0.56 of the time and solve 28 to 45 percent. Models with it read 1.00 and solve 51 to 73 percent." style="display:block; width:760px; height:436px"><img src="/_blob/5e531b00202a8e501af3e1b1a295ce19" alt="FourRoom, 8 models, R squared 0.90. Without the loss about 0.35 and 61 to 64 percent. With it 1.00 and 83 to 98 percent." style="display:block; width:760px; height:436px"></div>
<div style="display:flex; flex-direction:row; gap:36px; align-items:center"><img src="/_blob/2464dcea2b81c3e52841ddaef302836c" alt="The loss is the prediction loss plus 0.1 times the cross-entropy of a head that reads the segment length from the state and the action; the length is 1, 2 or 3." style="display:block; flex:none; width:673px; height:47px"><p class="note" style="flex:1; min-width:0">Each point is a model trained on variable lengths ℓ. The points form two groups, so R² is the size of the gap between them.</p></div>
<aside>{ha}</aside>
</section>
'''
open(f'{S}/slides/head.html', 'w').write(H)

# 3. order of the section
d = json.load(open(f'{S}/deck.json'))
o = [x for x in d['order'] if x not in ('shift', 'head', 'lenaxis', 'reach')]
i = o.index('div4') + 1; o[i:i] = ['shift', 'head', 'lenaxis', 'reach']; d['order'] = o
json.dump(d, open(f'{S}/deck.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(o[o.index('div4'):o.index('div4') + 6], len(o))
