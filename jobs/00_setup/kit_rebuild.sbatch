#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=kit_rebuild
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 4: refresh the Cloud Bursting kit with today's code (Reacher port, renderer switch, denormal flush) and the Reacher/AntSoccer job scripts.
K=/scratch/js16012/burst_kit; cd /scratch/js16012
tar tzf $K/code.tar.gz | grep -v '/$' > /scratch/js16012/tmp/kit_old_list.txt
( cat /scratch/js16012/tmp/kit_old_list.txt; find H-JEPA_official/stable_worldmodel/envs/dmcontrol -type f -not -name '*.pyc'; ls H-JEPA_official/h_jepa/config/train/reacher_*.yaml H-JEPA_official/h_jepa/config/train/base/reacher.yaml H-JEPA_official/h_jepa/config/eval/reacher_*.yaml H-JEPA_official/h_jepa/config/eval/scene_*.yaml H-JEPA_official/h_jepa/config/eval/humanoid_*.yaml H-JEPA_official/h_jepa/config/train/visual_antsoccer_* H-JEPA_official/h_jepa/config/*/visual_antsoccer_* 2>/dev/null; ls H-JEPA_official/h_jepa/*.py H-JEPA_official/scripts/data/*.py ) | sort -u | while read f; do [ -f "$f" ] && echo "$f"; done > /scratch/js16012/tmp/kit_new_list.txt
tar czf $K/code_dec4.tar.gz -T /scratch/js16012/tmp/kit_new_list.txt && echo "files $(wc -l < /scratch/js16012/tmp/kit_new_list.txt) old $(wc -l < /scratch/js16012/tmp/kit_old_list.txt)"; ls -la --block-size=M $K/code_dec4.tar.gz
mkdir -p $K/jobs_dec4 $K/data/eval_trajs/reacher; cp tmp/bypass/reacher_dl.sbatch tmp/bypass/reacher_prep.py tmp/bypass/reacher_prep.sbatch tmp/bypass/reacher_smoke.sbatch tmp/bypass/as_collect.sbatch tmp/bypass/pack_eval.sbatch tmp/bypass/pack_eval_plain.sbatch tmp/bypass/train_cpu.sbatch H-JEPA_official/scripts/slurm_nyu/hjepa_train.sbatch $K/jobs_dec4/ 2>&1; cp hjepa_home/eval_trajs/reacher/goal_offset_25_val.pt $K/data/eval_trajs/reacher/; ls $K/jobs_dec4; du -sh $K
