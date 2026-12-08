#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: Push-T far-goal tasks from the VALIDATION episodes (the first version drew them from the training set by default).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
P=/scratch/js16012/envs/hjepa/bin/python; cd /scratch/js16012/H-JEPA_official/h_jepa; rc=0
for spec in 100:120 125:150; do k=${spec%:*}; b=${spec#*:}; o=assets/eval_trajs/pusht/goal_offset_${k}_val.pt; rm -f $o
  $P scripts/generate_dataset_eval_trajs.py --config-name pusht_l2 --dataset-name pusht_expert_val --output-path $o --num-episodes 50 --goal-offset-steps $k --eval-budget $b --seed 42 2>&1 | grep -v -i warn | tail -4 | cut -c1-200; [ -f $o ] || rc=1; done
$P - <<'PY'
import torch, numpy as np
for k in (75, 100, 125):
    d = torch.load(f"assets/eval_trajs/pusht/goal_offset_{k}_val.pt", map_location="cpu", weights_only=False); ep = d["data"]; st = [np.asarray(t["state"], np.float32) for t in ep]
    print(k, "tasks", len(ep), "rows", len(st[0]), "| distinct source episodes", len(set(int(np.asarray(t["episode_idx"])[0]) for t in ep)), "| block move median %.1f" % np.median([np.linalg.norm(s[-1, 2:4] - s[0, 2:4]) for s in st]), "| block turn median %.2f" % np.median([abs(((s[-1, 4] - s[0, 4] + np.pi) % (2 * np.pi)) - np.pi) for s in st]))
PY
exit $rc
