#!/bin/bash
# wait for the smoke test; if it saved models, launch the far-window check on every evaluated model in all four environments, then print the analysis.
L=/scratch/js16012/H-JEPA_official/logs; H=/scratch/js16012/hjepa_home
until [ -z "$(timeout 60 squeue -u js16012 -h -j 25123948 -o %i 2>/dev/null)" ] && timeout 60 squeue -u js16012 -h >/dev/null 2>&1; do sleep 30; done
cat $L/wf_smoke_25123948.out | cut -c1-300
[ $(grep -c saved $L/wf_smoke_25123948.out) -ge 2 ] || { echo "SMOKE FAILED"; exit 1; }
rm -f $H/results/diag/wpfar_cube_smoke.json
for spec in ant:5 pusht:6 fourroom:2 cube:4; do e=${spec%:*}; n=${spec#*:}; for k in $(seq 0 $((n-1))); do arms=$(awk -v n=$n -v k=$k 'NR%n==k' wp_arms_$e.txt | tr '\n' ' '); sbatch --parsable --job-name=wf_${e}_$k --export=ALL,ENVN=$e,TAG=s$k,ARMS="$arms",WP_N=96 wpfar.sbatch >/dev/null; done; done
sleep 60; until timeout 60 squeue -u js16012 -h >/dev/null 2>&1 && [ -z "$(timeout 60 squeue -u js16012 -h -o %j | grep -E '^wf_')" ]; do sleep 240; done; date +%H:%M
/scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/wpfar_analysis.py 2>&1 | grep -v -i warn
