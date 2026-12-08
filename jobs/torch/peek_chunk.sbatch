#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=peek_chunk
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
cd /scratch/js16012/hjepa_home/results; /scratch/js16012/envs/hjepa/bin/python - <<'P'
import torch,glob
f=sorted(glob.glob('l2o_fixed2_fd2/ant_l2_seg/p42/chunks/*'))[0]; d=torch.load(f,weights_only=False,map_location='cpu'); print(f,type(d))
def show(x,p='',dep=0):
    if isinstance(x,dict):
        for k,v in list(x.items())[:40]: show(v,p+'/'+str(k),dep+1)
    elif hasattr(x,'shape'): print(p,tuple(x.shape),x.dtype)
    elif isinstance(x,(list,tuple)): print(p,'list',len(x),type(x[0]) if x else None); (show(x[0],p+'[0]',dep+1) if x and dep<4 else None)
    else: print(p,repr(x)[:80])
show(d)
P
