# Dec 8: join the two 25-task halves of the FourRoom 1-door set into one 50-task file in the generator's own format; link the two existing levels.
import torch, numpy as np, copy, sys
O='/scratch/js16012/hjepa_home/eval_trajs/ood_pieces/'
A=torch.load(O+'_gen_fourroom_s42/fourroom_tp35_cross1_goal35_n25_d1.pt',map_location='cpu',weights_only=False)
B=torch.load(O+'_gen_fourroom_s43/fourroom_tp35_cross1_goal35_n25_d1.pt',map_location='cpu',weights_only=False)
ref=torch.load(O+'../fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt',map_location='cpu',weights_only=False)
print('reference (2 doors) top keys',list(ref.keys()),'| task_info keys',[k for k in ref['task_info'] if k!='tasks'],'| data_config',ref['task_info'].get('data_config_path'),'seed',ref['task_info'].get('seed'),'cross',ref['task_info'].get('cross_n_rooms'),'max_steps',ref['task_info'].get('max_steps'))
e0=A['data'][0]; r0=ref['data'][0]
print('episode keys new',{k:(tuple(v.shape),str(v.dtype)) if hasattr(v,'shape') else (type(v).__name__,v) for k,v in e0.items()})
print('episode keys ref',{k:(tuple(v.shape),str(v.dtype)) if hasattr(v,'shape') else (type(v).__name__,v) for k,v in r0.items()})
assert set(e0.keys())==set(r0.keys()), 'episode columns differ from the reference set'
assert list(A.keys())==list(B.keys())==list(ref.keys()), 'top-level keys differ'
idxkeys=[k for k,v in e0.items() if 'idx' in k.lower() or k in ('id','episode')]
print('index-like columns',idxkeys,{k:(e0[k].flatten()[:3].tolist() if hasattr(e0[k],'flatten') else e0[k]) for k in idxkeys},'| second task of half A',{k:(A['data'][1][k].flatten()[:3].tolist() if hasattr(A['data'][1][k],'flatten') else A['data'][1][k]) for k in idxkeys},'| ref task 1',{k:(ref['data'][1][k].flatten()[:3].tolist() if hasattr(ref['data'][1][k],'flatten') else ref['data'][1][k]) for k in idxkeys})
out=copy.copy(A); data=list(A['data']); nA=len(data)
for j,ep in enumerate(B['data']):
    ep=dict(ep)
    for k in idxkeys:
        v=ep[k]
        if k=='ep_idx' or k=='episode_idx':                      # per-episode index: renumber 0..24 -> 25..49, as a single run of 50 would number them
            ep[k]=(torch.full_like(v,nA+j) if torch.is_tensor(v) else nA+j)
    data.append(ep)
tasks=[dict(t) for t in A['task_info']['tasks']]+[dict(t,episode_idx=nA+t['episode_idx']) for t in B['task_info']['tasks']]
out['data']=data; out['episodes_idx']=list(range(len(data))); out['start_steps']=[0]*len(data)
out['goal_steps']=list(A['goal_steps'])+list(B['goal_steps']); out['segment_lengths']=list(A['segment_lengths'])+list(B['segment_lengths'])
ti=dict(A['task_info']); ti['tasks']=tasks; ti['num_episodes']=len(data); ti['seed']=[A['task_info']['seed'],B['task_info']['seed']]
ti['merged_from']=['_gen_fourroom_s42 (tasks 0-24, seed 42)','_gen_fourroom_s43 (tasks 25-49, seed 43)']; out['task_info']=ti
assert len(data)==50 and len(tasks)==50 and all(t['segment_cross_n_rooms']==1 for t in tasks)
starts={tuple(np.round(t['segment_start_xy'],1))+tuple(np.round(t['segment_goal_xy'],1)) for t in tasks}; assert len(starts)==50, 'duplicate tasks across halves'
torch.save(out,O+'fourroom_doors1_goal35_n50_d1.pt'); print('MERGE_OK tasks',len(data),'distinct start-goal pairs',len(starts))
