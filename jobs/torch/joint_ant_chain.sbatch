#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 26: slide 12 for AntMaze. Four jointly trained AntMaze models (one per length rule), four processes on ONE GPU.
# Each: validation and training level-1 caches, the action-effect measurement (own output file, no shared JSON), the information measures.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
cd /scratch/js16012/H-JEPA_official/h_jepa; H=$HJEPA_HOME; P=/scratch/js16012/envs/hjepa/bin/python; pids=""
# Guard: the whole chain on 6 episodes of one model first (about 2 minutes); stop before the packed run if it fails.
A=seg_rand_uni; D=$H/ckpts/ant/$A/seed42; S=/scratch/js16012/tmp/bypass/smoke_joint_ant.pt; rm -f $S /scratch/js16012/tmp/bypass/smoke_info.json.json
$P l3_cache.py --split val --level 1 --max_episodes 6 --pretrained $D/${A}_object.ckpt --config $D/config.yaml --out $S 2>&1 | grep -v -i warn | tail -2
BP_CACHE=$S BP_OUT=smoke_bypass_joint.json BP_N=8 BP_GRID=3 $P diag_bypass.py ant $A 2>&1 | grep -v -i warn | tail -2
$P diag_info.py ant $D/${A}_object.ckpt $S /scratch/js16012/tmp/bypass/smoke_info.json --level 2 --held 2 2>&1 | grep -v -i warn | tail -2
[ -s /scratch/js16012/tmp/bypass/smoke_info.json.json ] && [ -s $H/results/diag/smoke_bypass_joint.json ] || { echo "GUARD FAILED"; exit 1; }; echo "guard passed"
for ARM in seg_fixed2 seg_rand_uni seg_rand_short seg_rand_long; do
 ( D=$H/ckpts/ant/$ARM/seed42; V=$H/l3cache/joint_${ARM}_l1_val.pt; T=$H/l3cache/joint_${ARM}_l1_train.pt
   [ -f $V ] || $P l3_cache.py --split val --level 1 --pretrained $D/${ARM}_object.ckpt --config $D/config.yaml --out $V 2>&1 | grep -v -i warn | tail -2
   BP_CACHE=$V BP_OUT=bypass_joint_ant_${ARM}.json BP_N=64 BP_GRID=7 $P diag_bypass.py ant $ARM 2>&1 | grep -v -i warn | tail -2
   [ -f $T ] || $P l3_cache.py --split train --level 1 --pretrained $D/${ARM}_object.ckpt --config $D/config.yaml --out $T 2>&1 | grep -v -i warn | tail -2
   $P diag_info.py ant $D/${ARM}_object.ckpt $T /scratch/js16012/tmp/info/jointtrain__ant_${ARM} --level 2 --held 2 2>&1 | grep -v -i warn | tail -2
   echo "[$ARM] chain done" ) 2>&1 | sed "s/^/[$ARM] /" & pids="$pids $!"; done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
for p in $pids; do wait $p; done; kill $mon 2>/dev/null; ls -la /scratch/js16012/tmp/info/jointtrain__ant_seg_*.json $H/results/diag/bypass_joint_ant_*.json; echo "rc=0 done"
