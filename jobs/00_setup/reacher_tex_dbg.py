"""Dec 4: which floor-texture mapping reproduces the recorded Reacher frames? Raw dm_control reacher, target hidden, material 'grid' varied."""
import numpy as np, h5py, hdf5plugin, re, os, mujoco
from PIL import Image
from dm_control.suite import reacher
O='/scratch/js16012/tmp/reacher_dbg'
print('mujoco', mujoco.__version__, flush=True)
with h5py.File('/scratch/js16012/hjepa_home/reacher_val.h5','r') as f:
    idx=[10,35,300,1000,5000]; px=[f['pixels'][i] for i in idx]; qp=[f['qpos'][i] for i in idx]; qv=[f['qvel'][i] for i in idx]
xml, assets = reacher.get_model_and_assets()
key=[k for k in assets if 'materials' in k][0]; base=assets[key].decode(); line=[l for l in base.split('\n') if 'material name="grid"' in l][0]; print('material line:', line.strip(), flush=True)
tl=[l for l in base.split('\n') if 'texture name="grid"' in l][0]; print('texture line:', tl.strip(), flush=True)
best=None
for uni in ('true','false'):
    for rep in ('1 1','2 2','.5 .5','4 4','3 3','.25 .25'):
        new=re.sub(r'texrepeat="[^"]*"', f'texrepeat="{rep}"', line); new=re.sub(r'texuniform="[^"]*"', f'texuniform="{uni}"', new)
        a=dict(assets); a[key]=base.replace(line,new).encode()
        try:
            ph=reacher.Physics.from_xml_string(xml, a); ph.named.model.geom_rgba['target',3]=0; outs=[]
            for q,v in zip(qp,qv):
                ph.data.qpos[:]=q; ph.data.qvel[:]=v; ph.forward(); outs.append(ph.render(224,224,0))
            d=np.mean([np.abs(o.astype(int)-p.astype(int)).mean() for o,p in zip(outs,px)]); print(f'texuniform={uni:5s} texrepeat={rep:8s} mean abs diff {d:6.2f}', flush=True)
            if best is None or d<best[0]: best=(d,uni,rep,outs)
        except Exception as e: print('fail',uni,rep,repr(e)[:200], flush=True)
d,uni,rep,outs=best; print('BEST', uni, rep, round(d,2))
Image.fromarray(np.concatenate([np.concatenate([o,p,np.clip(np.abs(o.astype(int)-p.astype(int))*4,0,255).astype(np.uint8)],1) for o,p in zip(outs[:3],px[:3])],0)).save(f'{O}/tex_best.png')
