# Dec 8: check the six OOD task files. Prints, per level, the shortest-path histogram (cells or doors), expert lengths and the proposed step budget.
import torch, numpy as np, collections, json, os, sys
O='/scratch/js16012/hjepa_home/eval_trajs/ood_pieces/'
M=np.array([[1,1,1,1,1,1,1,1],[1,0,0,1,1,0,0,1],[1,0,0,1,0,0,0,1],[1,1,0,0,0,1,1,1],[1,0,0,1,0,0,0,1],[1,0,1,0,0,1,0,1],[1,0,0,0,1,0,0,1],[1,1,1,1,1,1,1,1]])
def bfs(s,g):
    dist={s:0}; q=collections.deque([s])
    while q:
        c=q.popleft()
        if c==g: return dist[c]
        for di,dj in ((-1,0),(0,-1),(1,0),(0,1)):
            n=(c[0]+di,c[1]+dj)
            if n in dist or M[n]==1: continue
            dist[n]=dist[c]+1; q.append(n)
    return -1
cell=lambda xy:(int((xy[1]+6)/4),int((xy[0]+6)/4))
hist=lambda v:{int(k):int(c) for k,c in zip(*np.unique(np.asarray(v),return_counts=True))}
res={}
for cells,budget in ((3,350),(6,725),(9,1100)):
    f=O+f'ant_cells{cells}_n50.pt'
    if not os.path.exists(f): print('MISSING',f); continue
    d=torch.load(f,map_location='cpu',weights_only=False); ep=d['data']
    xy=[np.asarray(t['xy'],dtype=np.float64) for t in ep]; L=[len(x) for x in xy]
    gd=[bfs(cell(x[0]),cell(x[-1])) for x in xy]                      # cells between the first and last recorded position
    gg=[bfs(cell(x[0]),cell(np.asarray(t['goal_xy'][0],dtype=np.float64))) for x,t in zip(xy,ep)] if 'goal_xy' in ep[0] else None
    ti=d.get('task_info',{}); tk=ti.get('tasks') if isinstance(ti,dict) else None
    decl=hist([t['grid_distance'] for t in tk]) if tk else None
    pairs=len({(cell(x[0]),cell(np.asarray(t['goal_xy'][0],dtype=np.float64))) for x,t in zip(xy,ep)}) if gg else None
    sl=[float(np.linalg.norm(x[-1]-x[0])) for x in xy]
    print(f'AntMaze {cells} cells: {os.path.basename(f)} -> {os.path.realpath(f).split("eval_trajs/")[-1]} | tasks {len(ep)} | cells start-to-goal (declared) {decl} | recomputed start cell to goal cell {hist(gg) if gg else None} | start cell to last recorded cell {hist(gd)} | distinct start-goal cell pairs {pairs} | expert steps min/median/max {min(L)}/{int(np.median(L))}/{max(L)} | straight line median {np.median(sl):.1f} | proposed budget {budget} ({budget/np.median(L):.1f}x expert median)')
    res[f'ant{cells}']=dict(tasks=len(ep),declared=decl,recomputed=hist(gg) if gg else None,steps=[min(L),int(np.median(L)),max(L)],budget=budget,pairs=pairs)
door_between={(0,1):'top',(2,3):'bottom',(0,2):'left',(1,3):'right'}
def doors(a,b,closed):
    ra=int(a[1]>=112)*2+int(a[0]>=112); rb=int(b[1]>=112)*2+int(b[0]>=112)
    if ra==rb: return 0
    k=(min(ra,rb),max(ra,rb))
    if k in door_between: return 3 if door_between[k]==closed else 1
    return 2
for nd,goal,budget in ((1,35,98),(2,75,210),(3,115,322)):
    f=O+f'fourroom_doors{nd}_goal{goal}_n50_d1.pt'
    if not os.path.exists(f): print('MISSING',f); continue
    d=torch.load(f,map_location='cpu',weights_only=False); ep=d['data']; tk=d['task_info']['tasks']
    xy=[np.asarray(t['xy'],dtype=np.float64) for t in ep]; L=[len(x) for x in xy]
    decl=hist([t['segment_cross_n_rooms'] for t in tk]); rec=hist([doors(x[0],x[-1],t['closed_door']) for x,t in zip(xy,tk)])
    cd=collections.Counter(str(t['closed_door']) for t in tk); sl=[float(np.linalg.norm(x[-1]-x[0])) for x in xy]
    print(f'FourRoom {nd} door(s): {os.path.basename(f)} -> {os.path.realpath(f).split("eval_trajs/")[-1]} | tasks {len(ep)} | doors on the shortest path (stored) {decl} | recomputed from positions {rec} | closed door {dict(cd)} | frames per task {hist(L)} | straight line median {np.median(sl):.0f} px | distractors {d["task_info"].get("num_active_distractors")} | goal_offset_steps for eval {int(round(0.8*goal))}, proposed budget {budget} (2.8x the task length)')
    res[f'fourroom{nd}']=dict(tasks=len(ep),stored=decl,recomputed=rec,closed=dict(cd),frames=hist(L),budget=budget)
json.dump(res,open('/scratch/js16012/tmp/ood_pieces/verify.json','w'),indent=1)
