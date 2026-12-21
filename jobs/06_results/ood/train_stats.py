# Dec 8: do start-goal distances of 3/6/9 maze cells (AntMaze) and 1/2/3 doors (FourRoom) occur inside single TRAINING trajectories?
# numpy + h5py only (no torch, no checkpoints). Reads positions only from the training files.
import h5py, numpy as np, json, collections
H='/scratch/js16012/hjepa_home/'; out={}
# ---------------- AntMaze (medium maze, unit 4, offset 4; ogbench/locomaze/maze.py)
M=np.array([[1,1,1,1,1,1,1,1],[1,0,0,1,1,0,0,1],[1,0,0,1,0,0,0,1],[1,1,0,0,0,1,1,1],[1,0,0,1,0,0,0,1],[1,0,1,0,0,1,0,1],[1,0,0,0,1,0,0,1],[1,1,1,1,1,1,1,1]])
open_cells=[(i,j) for i in range(8) for j in range(8) if M[i,j]==0]
D=np.full((64,64),-1,int)
for s in open_cells:
    dist={s:0}; q=collections.deque([s])
    while q:
        c=q.popleft()
        for di,dj in ((-1,0),(0,-1),(1,0),(0,1)):
            n=(c[0]+di,c[1]+dj)
            if n in dist or M[n]==1: continue
            dist[n]=dist[c]+1; q.append(n)
    for g,d in dist.items(): D[s[0]*8+s[1],g[0]*8+g[1]]=d
pc={int(d):int((D==d).sum()) for d in range(1,int(D.max())+1)}
print('AntMaze medium: open cells',len(open_cells),'| ordered start-goal cell pairs by shortest-path distance',pc,'| largest distance',int(D.max()))
out['ant_pairs']=pc
h=h5py.File(H+'visual_antmaze_medium_explore_stitch_train.h5','r'); xy=h['xy'][:]; off=h['ep_offset'][:]; ln=h['ep_len'][:]
ci=((xy[:,1]+4+2)/4).astype(int); cj=((xy[:,0]+4+2)/4).astype(int); ci=np.clip(ci,0,7); cj=np.clip(cj,0,7); cell=ci*8+cj
print('AntMaze train: episodes',len(off),'steps per episode min/median/max',int(ln.min()),int(np.median(ln)),int(ln.max()),'| share of steps in a wall cell (rounding)',float(np.mean(M[ci,cj]==1)))
mx=np.zeros(len(off),int); se=np.zeros(len(off),int)
for e,(o,l) in enumerate(zip(off,ln)):
    u=np.unique(cell[o:o+l]); u=u[M[u//8,u%8]==0]
    mx[e]=D[np.ix_(u,u)].max() if len(u) else 0
    se[e]=D[cell[o],cell[o+l-1]]
r={'traj_max_hist':{int(k):int(v) for k,v in zip(*np.unique(mx,return_counts=True))}}
for d in (3,5,6,7,9): r[f'share_traj_with_pair_ge_{d}']=float(np.mean(mx>=d))
print('AntMaze train: largest shortest-path distance between two cells visited in ONE trajectory, histogram',r['traj_max_hist'])
print('   share of trajectories holding a pair at >= 3 / 5 / 6 / 7 / 9 cells:',' / '.join(f"{r[f'share_traj_with_pair_ge_{d}']:.4f}" for d in (3,5,6,7,9)))
L=int(ln.min())
C=np.stack([cell[o:o+L] for o in off])   # episodes x steps (all same length if fixed)
for W in (20,40,60,77,153,225):
    if W>=L: continue
    a=C[:,:-W].ravel(); b=C[:,W:].ravel(); d=D[a,b]; d=d[d>=0]
    r[f'win{W}']={f'ge{k}':float(np.mean(d>=k)) for k in (3,6,9)}; r[f'win{W}']['median']=float(np.median(d)); r[f'win{W}']['max']=int(d.max())
    print(f'   windows of {W} env steps: start-to-end cells median {np.median(d):.0f}, max {d.max()}, share >= 3 / 6 / 9 cells: {np.mean(d>=3):.4f} / {np.mean(d>=6):.5f} / {np.mean(d>=9):.6f}')
out['ant_train']=r
# ---------------- FourRoom (224 px, walls at 112; doors top (112,56) bottom (112,168) left (56,112) right (168,112))
h=h5py.File(H+'fourroom_tp35_d1.h5','r'); xy=h['xy'][:]; off=h['ep_offset'][:]; ln=h['ep_len'][:]; cd=h['closed_door_idx'][:]
print('FourRoom train: episodes',len(off),'steps per episode min/median/max',int(ln.min()),int(np.median(ln)),int(ln.max()),'| xy range',xy.min(0),xy.max(0))
room=(xy[:,1]>=112).astype(int)*2+(xy[:,0]>=112).astype(int)   # 0 top_left 1 top_right 2 bottom_left 3 bottom_right
door_between={(0,1):0,(2,3):1,(0,2):2,(1,3):3}                    # DOOR_ORDER top, bottom, left, right
T=np.zeros((4,4,5),int)                                           # doors on the shortest path given rooms a,b and closed door (index 4 = none)
for a in range(4):
    for b in range(4):
        for c in range(5):
            if a==b: T[a,b,c]=0
            elif (min(a,b),max(a,b)) in door_between: T[a,b,c]=3 if door_between[(min(a,b),max(a,b))]==c else 1
            else: T[a,b,c]=2
cdx=np.where(cd<0,4,cd)
const=np.mean([len(np.unique(cd[o:o+l]))==1 for o,l in zip(off,ln)])
print('   closed door constant within an episode: share',float(const),'| episodes with a closed door: share',float(np.mean([cd[o]>=0 for o in off])))
L=int(ln.min()); R=np.stack([room[o:o+L] for o in off]); Cd=np.stack([cdx[o:o+L] for o in off])
mx=np.zeros(len(off),int)
for e in range(len(off)):
    u=np.unique(R[e]); mx[e]=max(T[a,b,Cd[e,0]] for a in u for b in u)
r={'traj_max_hist':{int(k):int(v) for k,v in zip(*np.unique(mx,return_counts=True))}}
for k in (1,2,3): r[f'share_traj_with_pair_ge_{k}']=float(np.mean(mx>=k))
print('FourRoom train: largest door count between two positions of ONE trajectory, histogram',r['traj_max_hist'],'| share >= 1 / 2 / 3 doors:',' / '.join(f"{r[f'share_traj_with_pair_ge_{k}']:.4f}" for k in (1,2,3)))
for W in (20,35,40,60,75,115):
    a=R[:,:-W]; b=R[:,W:]; d=T[a,b,Cd[:,:-W]].ravel()
    r[f'win{W}']={f'eq{k}':float(np.mean(d==k)) for k in (0,1,2,3)}
    print(f'   windows of {W} env steps: share with exactly 0 / 1 / 2 / 3 doors between start and end: '+' / '.join(f'{np.mean(d==k):.4f}' for k in (0,1,2,3)))
out['fourroom_train']=r
json.dump(out,open('/scratch/js16012/tmp/ood_pieces/train_stats.json','w'),indent=1)
