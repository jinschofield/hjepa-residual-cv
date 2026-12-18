#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=03:00:00
#SBATCH --job-name=idwm_smoke
#SBATCH --output=/scratch/js16012/idwm_work/logs/%x_%j.out
# Dec 11 (fidelity pass). ID-WM CPU smoke job (no GPU-hours). Steps; each prints PASS/FAIL, the summary is in $W/smoke/summary.txt:
#  1 unit tests (tiny dims)                     4 tiny end-to-end: train tiny HL + both LL presets on the VALIDATION latents (smoke
#  2 SD-VAE weights: reconstruction PSNR on       only, never used for results), evaluate ID-WM on 2 tasks for 130 steps (crosses
#    64 val frames; encode the val split plain    one plan boundary), the Table-7 flat baseline for 130 steps and the horizon-5 flat
#    and with the 4 rotations (checked)          baseline for 30 steps, through the real H-JEPA harness
#  3 task files d=25, 50 with the d=75 file's  5 ablation path (only if the H-JEPA Push-T checkpoint and level-1 val cache are here)
#    sampler (regenerates d=75 first and checks it matches; README-recipe fallback when the reference has no task_info)
source /scratch/js16012/baselines/idwm/kit/jobs/idwm_common.sh
export HJEPA_DEVICE=cpu CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=24
SM=$W/smoke; mkdir -p $SM; rm -f $SM/SMOKE_OK; : > $SM/summary.txt; cd $I
res() { echo "$1 $2" | tee -a $SM/summary.txt; }

stage "1 unit tests"
$P -m unittest discover -s tests -v 2>&1 | tail -40; [ ${PIPESTATUS[0]} -eq 0 ] && res PASS unit_tests || res FAIL unit_tests

stage "2 SD-VAE check + validation latents (CPU), plain and with the 4 rotations (tests the augmentation path)"
$P scripts/encode_pusht.py --h5 $VALH5 --out $SM/latents_val.pt --vae $VAE --device cpu --workers 4 --check_recon 64 2>&1 | tee $SM/encode_val.log | tail -8
psnr=$(grep -o "PSNR [0-9.]*" $SM/encode_val.log | awk '{print $2}')
[ -f $SM/latents_val.pt ] && [ -n "$psnr" ] && awk "BEGIN{exit !($psnr >= 22)}" && res PASS "sd_vae (PSNR $psnr dB)" || res FAIL "sd_vae (PSNR ${psnr:-none}; expect >= 22 at 64x64)"
$P scripts/encode_pusht.py --h5 $VALH5 --out $SM/latents_val_rot4.pt --vae $VAE --device cpu --workers 4 --rotations 4 2>&1 | tail -2
$P - <<PY 2>&1 | tee -a $SM/summary.txt
import torch
a = torch.load("$SM/latents_val.pt", weights_only=False); b = torch.load("$SM/latents_val_rot4.pt", weights_only=False); N = a["lat"].shape[0]
ok = b["lat"].shape[0] == 4 * N and torch.equal(b["lat"][:N], a["lat"]) and len(b["ep_offset"]) == 4 * len(a["ep_offset"]) and "prop" in b
# a 180-degree turn twice is the identity for actions; rotation 2 negates actions and maps proprio xy -> 512 - xy
ok &= torch.allclose(b["act"][2 * N : 3 * N], -a["act"], atol=1e-5) and torch.allclose(b["prop"][2 * N : 3 * N, :2], 512 - a["prop"][:, :2], atol=1e-3)
print(("PASS" if ok else "FAIL"), "rotation_augmentation", tuple(b["lat"].shape), "act std", b["act_std"].tolist())
PY

stage "3 task files d=25, 50 (validation split, the d=75 file's sampler)"
$P scripts/make_tasks.py $REF75 $TASKS 25 50 --check 2>&1 | grep -vE "policy call number" | tail -15
[ -f $TASKS/goal_offset_25_val.pt ] && [ -f $TASKS/goal_offset_50_val.pt ] && res PASS task_files || res WARN "task_files (reproduction at d=25/50 blocked; the GPU job still runs d=75)"

stage "4 tiny end-to-end on CPU (smoke models trained on validation latents; never used for results)"
rm -rf $SM/hl $SM/hl_vec $SM/ll $SM/ll_wide $SM/ll_narrow   # Dec 11: never resume smoke models from an older run (the Dec 10 CDiT checkpoint has old keys)
$P scripts/train_hl.py --kind native --data $SM/latents_val_rot4.pt --val_data $SM/latents_val.pt --out $SM/hl --size tiny --steps 60 --batch 16 --timesteps 50 --ddim_steps 5 --val 64 --val_every 30 --log_every 30 --keep "" 2>&1 | tail -4
for pr in wide narrow; do
  $P scripts/train_ll.py --data $SM/latents_val_rot4.pt --val_data $SM/latents_val.pt --out $SM/ll_$pr --preset $pr --steps 40 --batch 8 --n_val 64 --val_every 20 --log_every 20 --depth 1 2>&1 | tail -2
  [ -f $SM/ll_$pr/check.json ] && res PASS "train_ll_$pr" || res FAIL "train_ll_$pr"
done
OV="solver.idwm.hl_ckpt=$SM/hl/final.pt solver.idwm.ll_ckpt=$SM/ll_wide/final.pt solver.idwm.vae=$VAE solver.idwm.n_samples=8 solver.idwm.topk=2 solver.idwm.iters=2 solver.idwm.amp=false eval.num_eval=2 eval.chunk_size=2"
rm -rf $SM/eval_idwm $SM/eval_flat7 $SM/eval_flat5
$P scripts/eval_idwm.py configs/pusht_idwm.yaml $SM/eval_idwm $OV eval.eval_budget=130 2>&1 | grep -vE "policy call number" | tail -6
$P scripts/eval_idwm.py configs/pusht_idwm.yaml $SM/eval_flat7 $OV solver.idwm.mode=flat solver.idwm.flat_horizon=25 plan_config.horizon=25 plan_config.receding_horizon=25 eval.eval_budget=130 2>&1 | grep -vE "policy call number" | tail -4
$P scripts/eval_idwm.py configs/pusht_idwm.yaml $SM/eval_flat5 ${OV/ll_wide/ll_narrow} solver.idwm.mode=flat eval.eval_budget=40 2>&1 | grep -vE "policy call number" | tail -4
$P - <<PY 2>&1 | tee -a $SM/summary.txt
import json, glob
ok = True
for d, plans, calls in (("$SM/eval_idwm", 2, 6), ("$SM/eval_flat7", None, 2), ("$SM/eval_flat5", None, 2)):
    try:
        s = json.load(open(d + "/protocol.json")); c = json.load(open(sorted(glob.glob(d + "/chunks/*.json"))[0])); r = c["solve_records"]
        hl = [x for x in r if "hl_cost" in x]
        good = s["plan_boundary_success_rate"] is not None and len(r) == calls and (plans is None or len(hl) == plans)
        print(("PASS" if good else "FAIL"), "eval", d.split("/")[-1], "calls", len(r), "(expect", calls, ") HL plans", len(hl), "boundaries", s["boundaries"],
              "per-step", s["per_step_success_rate"], "plan-boundary", s["plan_boundary_success_rate"])
        ok &= good
    except Exception as e:
        print("FAIL eval", d, repr(e)); ok = False
PY

stage "5 ablation path (H-JEPA level-1 latents), if its files are here"
CK=$H/ckpts/pusht/pusht_hjepa_l2/seed42/pusht_hjepa_l2_object.ckpt; LC=$H/l3cache/pusht_l1_val.pt
if [ -f $CK ] && [ -f $LC ]; then
  $P scripts/train_hl.py --kind vector --data $LC --val_data $LC --out $SM/hl_vec --size tiny --steps 60 --batch 16 --timesteps 50 --ddim_steps 5 --n_tok 8 --val 64 --val_every 30 --log_every 30 --keep "" 2>&1 | tail -2
  rm -rf $SM/eval_latent
  $P scripts/eval_idwm.py configs/pusht_idwm_latent.yaml $SM/eval_latent policy=$CK solver.idwm.hl_ckpt=$SM/hl_vec/final.pt solver.idwm.n_samples=8 solver.idwm.topk=2 solver.idwm.iters=2 solver.idwm.amp=false eval.num_eval=2 eval.chunk_size=2 eval.eval_budget=30 2>&1 | grep -vE "policy call number" | tail -4
  [ -f $SM/eval_latent/protocol.json ] && res PASS ablation_path || res FAIL ablation_path
else res SKIP "ablation_path (no $CK or $LC on this cluster)"; fi

stage "summary"; cat $SM/summary.txt
if ! grep -q "^FAIL" $SM/summary.txt; then date '+%F %T' > $SM/SMOKE_OK; echo "SMOKE OK"; else echo "SMOKE FAILED (see above)"; exit 1; fi
