# Dec 11. Body of dist_smoke.sbatch: every new path at tiny size on the real data and code, about 0.5-1 GPU-hour.
#  1 unit tests; 2 caches (30 episodes) + tiny heads (200 steps) for ALL four training units packed (FourRoom s42, AntMaze s42 s43 s44: the
#  seed-43/44 objects and twins are checked too); 3 planner with each FourRoom head on 2 tasks (planner seed 42), as ONE packed evaluation job
#  would run them (units one after another); 4 AntMaze s43 with the QRL head on 2 tasks; 5 FourRoom far goals with the HILP head on 2 tasks.
# Outputs are *_smoke (deleted at a re-run). Writes $KD/SMOKE_OK only if every step passes; the chain submits nothing else until then.
source ${DIST_COMMON:-/scratch/js16012/burst_dist/jobs/dist_common.sh} || exit 9
export SMOKE=1 DIST_COMMON=$JD/dist_common.sh; SECONDS=0; rm -f $KD/SMOKE_OK; fails=""; ok() { echo "SMOKE STEP $1: $([ $2 -eq 0 ] && echo PASS || echo FAIL)"; [ $2 -eq 0 ] || fails="$fails $1"; }
rm -rf $H/distheads_smoke $H/l3cache/dist_*_l2z_smoke_*.pt; for u in $(train_units); do IFS=: read -r e t <<< "$u"; drow $e $t; rm -rf $H/results/$TWIN/*_dc_*_smoke; done
stage "smoke on $(cat /proc/sys/kernel/hostname 2>/dev/null)"; patched && echo "hook present" || echo "hook MISSING (steps 3-5 will fail)"
bash $JD/dist_train_body.sh 2>&1 | grep -E "ENC|saved|BLOCKED|^\[|rc=|DIFFERENT|MISSING|ALL TESTS|caches done|rror" | cut -c1-300; ok 2-train-all-units ${PIPESTATUS[0]}
EUNITS="fourroom:42:crl:1+fourroom:42:qrl:1+fourroom:42:hilp:1" bash $JD/dist_eval_body.sh 2>&1 | grep -E "ENC|BLOCKED|RESULT|LEDGER|distance|GL:|rc=|rror" | cut -c1-300; ok 3-fourroom-3-units ${PIPESTATUS[0]}
EUNITS="ant:43:qrl:1" bash $JD/dist_eval_body.sh 2>&1 | grep -E "ENC|BLOCKED|RESULT|LEDGER|distance|GL:|rc=|rror" | cut -c1-300; ok 4-ant-s43-qrl ${PIPESTATUS[0]}
EUNITS="fourroom:42:hilp:2" bash $JD/dist_eval_body.sh 2>&1 | grep -E "ENC|BLOCKED|RESULT|LEDGER|distance|rc=|rror" | cut -c1-300; ok 5-far-hilp ${PIPESTATUS[0]}
for f in $H/distheads_smoke/*/*/*/train.log; do [ -f $f ] && echo "$f: $(grep -o '"it_per_s": [0-9.]*' $f | tail -1)"; done
echo "elapsed ${SECONDS}s"
if [ -z "$fails" ]; then echo "$(date) all smoke steps passed" > $KD/SMOKE_OK; echo "SMOKE PASS"; exit 0; else echo "SMOKE FAIL:$fails"; exit 1; fi
