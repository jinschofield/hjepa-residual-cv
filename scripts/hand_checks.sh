#!/bin/bash
# Six read-only checks whose output the author reads (22 Dec 2026).  On 22 Dec the agent ran the script on Torch and the author read the output.  Each part prints the command and then its output.
# Nothing is written, no job is submitted, and no model is loaded.  Run from anywhere:  bash scripts/hand_checks.sh | less
H=${HJEPA_HOME:-/scratch/js16012/hjepa_home}; R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
P=fourroom_l2o_fixed2; Q=fourroom_l2o_fact_fixed2_resid
run() { echo; echo "\$ $*"; eval "$*"; }
echo "=================================================================="
echo "CHECK 1. One variable changed: the plain and the residual FourRoom models are trained with the same configuration."
echo "Expect: the diff shows the model name only.  The residual arm then adds two flags (second command)."
run "diff $H/ckpts/fourroom/$P/seed42/config.yaml $H/ckpts/fourroom/$Q/seed42/config.yaml"
run "sed -n 4p jobs/06_results/launch_fixed_resid.sh | cut -c1-260"
echo
echo "=================================================================="
echo "CHECK 2. The change is one line of the model, and the training loss uses it."
echo "Expect: mode resid returns state + eps (model), and the loss is taken on that sum (training)."
run "grep -n -A4 'def factored_combine' h_jepa/models/jepa.py | cut -c1-200"
run "grep -n -B3 -A1 'pred = jepa3.factored_combine' h_jepa/train_l3.py | cut -c1-200"
echo
echo "=================================================================="
echo "CHECK 3. The causal tests change the gradient of the search and leave every imagined value unchanged."
echo "Expect: 'idcut' (route blocked) passes z.detach() to the same sum, and 'idadd' (route added to plain) adds z - z.detach(), which is zero in value."
run "grep -n -A5 '_zm in (\"idcut\", \"idadd\")' h_jepa/models/jepa.py | cut -c1-230"
echo
echo "=================================================================="
echo "CHECK 4. Two values of Table 2 from the raw result files (training seed 42, planner seeds 42, 43, 44)."
echo "Expect: plain 64, 68, 70 (mean 67.3) and residual 98, 98, 100 (mean 98.7)."
run "grep -H success_rate $H/results/${P}_fd2/fourroom_l2_seg/p4{2,3,4}/metrics.yaml $H/results/${Q}_fd2/fourroom_l2_seg/p4{2,3,4}/metrics.yaml | sed 's#$H/results/##'"
echo
echo "=================================================================="
echo "CHECK 5. Both models are evaluated on the same tasks with the same planner settings."
echo "Expect: the two evaluation configurations differ in the checkpoint path and in the output folder only."
run "diff $H/results/${P}_fd2/fourroom_l2_seg/p42/eval_config.yaml $H/results/${Q}_fd2/fourroom_l2_seg/p42/eval_config.yaml"
echo
echo "=================================================================="
echo "CHECK 6. The predictions for the published remedies were committed before the first result existed."
echo "Expect: the first commit (13:05 on 22 Dec) holds the five predictions; the later commits add dated addenda (insertions, no deletions);"
echo "        the oldest result file of any remedy is later than 13:05."
run "git log --reverse --date=format:'%d %b %H:%M' --format='%ad  %h  %s' -- docs/baselines_prediction_dec22.md | cut -c1-110"
run "git diff --shortstat 59eb1d1 HEAD -- docs/baselines_prediction_dec22.md"
run "ls -l --time-style=+%H:%M $H/results/*l2o_fixed2_fd2/*_l2_seg*_{acid,grasp}/p4?/chunks/tasks_000-001.json $H/results/*l2o_fixed2_{awm,skill}_fd2/*_l2_seg/p4?/chunks/tasks_000-001.json 2>/dev/null | awk '{print \$6, \$7}' | sed 's#$H/results/##' | sort | head -3"
