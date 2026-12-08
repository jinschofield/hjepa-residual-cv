#!/bin/bash
cd /scratch/js16012/H-JEPA_official/h_jepa && export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
H=$HJEPA_HOME; A=seg_rand_uni; D=$H/ckpts/ant/$A/seed42; S=/scratch/js16012/tmp/bypass/smoke_joint_ant.pt; P=/scratch/js16012/envs/hjepa/bin/python
timeout 500 $P l3_cache.py --split val --level 1 --max_episodes 6 --pretrained $D/${A}_object.ckpt --config $D/config.yaml --out $S 2>&1 | grep -v -i warn | tail -3
BP_CACHE=$S BP_OUT=smoke_bypass_joint.json BP_N=8 BP_GRID=3 timeout 400 $P diag_bypass.py ant $A 2>&1 | grep -v -i warn | tail -3
timeout 400 $P diag_info.py ant $D/${A}_object.ckpt $S /scratch/js16012/tmp/bypass/smoke_info.json --level 2 --held 2 --device cpu 2>&1 | grep -v -i warn | tail -3
python3 -c "
import json;d=json.load(open('/scratch/js16012/tmp/bypass/smoke_info.json'));print('INFO',{k:d.get(k) for k in('eff_rank','mi_inv_pred','nmse1','error')})
b=json.load(open('$H/results/diag/smoke_bypass_joint.json'));print('BYPASS',{k:(v.get('jac_sv_mean'),v['landscape']['best']['median']) for k,v in b.items()})"
echo SMOKE_DONE
