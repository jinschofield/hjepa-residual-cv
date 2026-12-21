#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: Push-T tasks with the goal 150 and 200 raw steps ahead. The validation set has no episodes that long, so these come from long TRAINING episodes.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
P=/scratch/js16012/envs/hjepa/bin/python; cd /scratch/js16012/H-JEPA_official/h_jepa; rc=0
for spec in 150:180 200:240; do k=${spec%:*}; b=${spec#*:}; o=assets/eval_trajs/pusht/goal_offset_${k}_train.pt; rm -f $o
  $P scripts/generate_dataset_eval_trajs.py --config-name pusht_l2 --dataset-name pusht_expert_train --output-path $o --num-episodes 50 --goal-offset-steps $k --eval-budget $b --seed 42 2>&1 | grep -v -i warn | tail -3 | cut -c1-200; [ -f $o ] || rc=1; done
$P - <<'PY'
import torch, numpy as np
for k, s in ((75, "val"), (100, "val"), (125, "val"), (150, "train"), (200, "train")):
    d = torch.load(f"assets/eval_trajs/pusht/goal_offset_{k}_{s}.pt", map_location="cpu", weights_only=False); ep = d["data"]; st = [np.asarray(t["state"], np.float32) for t in ep]
    print(k, s, "tasks", len(ep), "| distinct source episodes", len(set(int(np.asarray(t["episode_idx"])[0]) for t in ep)), "| block move median %.1f" % np.median([np.linalg.norm(x[-1, 2:4] - x[0, 2:4]) for x in st]), "| block turn median %.2f" % np.median([abs(((x[-1, 4] - x[0, 4] + np.pi) % (2 * np.pi)) - np.pi) for x in st]), "| agent path median %.0f" % np.median([np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1).sum() for x in st]))
PY
exit $rc
