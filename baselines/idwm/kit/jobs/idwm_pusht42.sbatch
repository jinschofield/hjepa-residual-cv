#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --job-name=idwm_pusht42
#SBATCH --output=/scratch/js16012/idwm_work/logs/%x_%j.out
# Dec 11 (fidelity pass). ID-WM-native, Push-T, training seed 42 = planner seed 42: encode -> train -> evaluate, one A100 (CV account).
# Every stage skips finished work (STAGE_* markers, last.pt checkpoints every 10 min, per-chunk evaluation files), so resubmitting the
# SAME command after a timeout or preemption continues where it stopped. Never trains on the validation split.
#   S1 encode the training split with the four 90-degree rotations (Sec 4.6) and the validation split (unrotated, training statistics)
#   S2 high level (CDiT-S after NWM, 100k steps x 256) and BOTH low levels (DINO-WM vision config "wide" and ID-WM Table 12 "narrow",
#      200k steps x 32 each, with DINO-WM's proprio stream) side by side; the low level with the lower validation open-loop error is used
#   S3 evaluations, three processes on the GPU, headline rows first:
#      p1: ID-WM d75 budget 1875
#      p2: ID-WM d50 budget 1875 -> ID-WM d25 budget 1875
#      p3: flat Table-7 (horizon 25, execute 25, 15 replans) d25 / d50 / d75 budget 1875 -> H-JEPA-protocol rows (budget 90) ->
#          [only with IDWM_FLAT5_1875=1] flat horizon-5 rows at budget 1875
#   S4 summary ($J/summary.txt): plan-boundary success at budget 1875 (paper protocol; headline) and per-step success (secondary)
source /scratch/js16012/baselines/idwm/kit/jobs/idwm_common.sh
J=$W/pusht42_v2; mkdir -p $J/logs $J/eval; cd $I          # v2 = Dec 11 fidelity pass; v1 outputs are incompatible
gpu_log $J/logs/gpu_util.csv & GL=$!; trap "kill $GL 2>/dev/null" EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

stage "S0 prerequisites"
[ -f $W/smoke/SMOKE_OK ] || { echo "smoke job has not passed ($W/smoke/SMOKE_OK missing): stop"; exit 1; }
[ -f $TRAINH5 ] && [ "$(stat -L -c %s $TRAINH5)" -eq $TRAINBYTES ] || { echo "full training file $TRAINH5 missing: stop"; exit 1; }
[ -f $VAE/diffusion_pytorch_model.safetensors ] || { echo "no SD-VAE weights in $VAE: stop"; exit 1; }

stage "S1 latents (training split x 4 rotations; validation split unrotated)"
LTR=$W/latents_train_rot4.pt; LVA=$W/latents_val_rot4stats.pt
if [ ! -f $LTR ]; then
  $P scripts/encode_pusht.py --h5 $TRAINH5 --out $LTR --vae $VAE --rotations 4 --workers 11 --check_recon 64 || exit 1
fi
[ -f $LVA ] || $P scripts/encode_pusht.py --h5 $VALH5 --out $LVA --vae $VAE --workers 4 --act_stats $LTR || exit 1
echo done > $J/STAGE_S1

stage "S2 training (high level, wide and narrow low levels in parallel)"
HLA="--kind native --data $LTR --val_data $LVA --out $J/hl --size S --patch 1 --delta 5 --timesteps 250 --ddim_steps 25 --steps 100000 --batch 256 --seed 42"
LLA="--data $LTR --val_data $LVA --seed 42 --steps 200000 --batch 32"
HP=""; WP=""; NP=""
[ -f $J/hl/final.pt ] || { $P scripts/train_hl.py $HLA > $J/logs/train_hl.out 2>&1 & HP=$!; }
[ -f $J/ll_wide/final.pt ] || { $P scripts/train_ll.py $LLA --preset wide --out $J/ll_wide > $J/logs/train_ll_wide.out 2>&1 & WP=$!; }
[ -f $J/ll_narrow/final.pt ] || { $P scripts/train_ll.py $LLA --preset narrow --out $J/ll_narrow > $J/logs/train_ll_narrow.out 2>&1 & NP=$!; }
for p in $HP $WP $NP; do wait $p; done
for m in hl ll_wide ll_narrow; do [ -f $J/$m/final.pt ] || { echo "$m training failed"; tail -20 $J/logs/train_$m.out; exit 1; }; done
grep CHECK $J/logs/train_ll_wide.out | tail -1; grep CHECK $J/logs/train_ll_narrow.out | tail -1
$P - <<PY || exit 1
import json
J = "$J"; c = {m: json.load(open(f"{J}/ll_{m}/check.json")) for m in ("wide", "narrow")}
best = min(c, key=lambda m: c[m]["select_mse"])
json.dump({"used": best, "rule": "lower validation open-loop error (mean of 5-step rollout MSE from 1 and from 3 history frames)",
           "select_mse": {m: c[m]["select_mse"] for m in c}, "check": c}, open(f"{J}/ll_select.json", "w"), indent=1)
open(f"{J}/LL_USED", "w").write(f"{J}/ll_{best}/final.pt\n")
print("low level used:", best, {m: round(c[m]["select_mse"], 5) for m in c})
PY
echo "done (low level: $(cat $J/LL_USED))" > $J/STAGE_S2

stage "S3 evaluations"
LL=$(cat $J/LL_USED); BASE="solver.idwm.hl_ckpt=$J/hl/final.pt solver.idwm.ll_ckpt=$LL solver.idwm.vae=$VAE seed=42"
FLAT7="solver.idwm.mode=flat solver.idwm.flat_horizon=25 plan_config.horizon=25 plan_config.receding_horizon=25"
FLAT5="solver.idwm.mode=flat"
ev() {  # ev <name> <distance> <budget> <overrides...>
  local n=$1 d=$2 b=$3; shift 3
  local o=$J/eval/$n tf=$(taskfile $d) cs=$([ $b -gt 200 ] && echo 5 || echo 10)
  [ -f $o/protocol.json ] && { echo "$n: done"; return 0; }
  [ -f $tf ] || { echo "$n: no task file $tf, skipped"; return 0; }
  IDWM_DIAG=$o/solver_diag.jsonl $P scripts/eval_idwm.py configs/pusht_idwm.yaml $o $BASE "$@" load_eval_trajs_path=$tf eval.goal_offset_steps=$d eval.eval_budget=$b eval.chunk_size=$cs > $J/logs/eval_$n.out 2>&1
  grep -E "^PROTOCOL|success_rate" $J/logs/eval_$n.out | tail -1
}
( ev idwm_d75_b1875 75 1875 ) &
( ev idwm_d50_b1875 50 1875; ev idwm_d25_b1875 25 1875 ) &
( for d in 25 50 75; do ev flat7_d${d}_b1875 $d 1875 $FLAT7; done
  ev idwm_d75_b90 75 90; ev flat5_d75_b90 75 90 $FLAT5
  if [ "${IDWM_FLAT5_1875:-0}" = 1 ]; then for d in 25 50 75; do ev flat5_d${d}_b1875 $d 1875 $FLAT5; done; fi ) &
wait
echo done > $J/STAGE_S3

stage "S4 summary"
$P - <<PY | tee $J/summary.txt
import json, os
J = "$J"
sel = json.load(open(J + "/ll_select.json"))
print("Push-T, ID-WM re-implementation (SD-VAE 64x64 -> 4x8x8; CDiT-S high level after NWM; DINO-WM low level with proprio; 4x90-degree")
print("rotation augmentation), training/planner seed 42, 50 tasks per row. Low level used:", sel["used"], sel["select_mse"])
def row(n):
    p = J + "/eval/" + n + "/protocol.json"
    if not os.path.exists(p): return None
    return json.load(open(p))
print()
print("HEADLINE (paper protocol: plan-boundary success, budget 1875 env steps = 15 plans) vs ID-WM Table 3 (vision Push-T)")
paper = {"idwm": {25: .90, 50: .60, 75: .50}, "flat7": {25: .84, 50: .16, 75: .00}}
print(f"{'method':<28}{'d=25':>14}{'d=50':>14}{'d=75':>14}")
for key, name in (("idwm", "ID-WM (ours)"), ("flat7", "DINO-WM flat, Table-7 cfg")):
    cells = []
    for d in (25, 50, 75):
        s = row(f"{key}_d{d}_b1875"); pb = None if s is None else s["plan_boundary_success_rate"]
        cells.append(f"{('-' if pb is None else f'{pb / 100:.2f}')} ({paper[key][d]:.2f})")
    print(f"{name:<28}" + "".join(f"{c:>14}" for c in cells))
print("cells: ours (paper). Paper rows: ID-WM .90/.60/.50, DINO-WM .84/.16/.00 (Table 3).")
print()
print("ALL ROWS (per-step = H-JEPA rule, success at any step; secondary)")
print(f"{'run':<20}{'plan-boundary %':>17}{'per-step %':>12}{'mean HL plans':>15}")
for n in sorted(os.listdir(J + "/eval")):
    s = row(n)
    if s is None: print(f"{n:<20}  not finished"); continue
    hp = s["mean_hl_plans"]
    print(f"{n:<20}{str(s['plan_boundary_success_rate']):>17}{s['per_step_success_rate']:>12.1f}{(f'{hp:.2f}' if hp is not None else '-'):>15}")
PY
