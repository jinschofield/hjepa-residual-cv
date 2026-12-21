#!/bin/bash
H=/scratch/js16012/hjepa_home
squeue -u js16012 -h -o "%j %T" > /scratch/js16012/tmp/bypass/q.txt
echo "QUEUE: $(grep -c RUNNING /scratch/js16012/tmp/bypass/q.txt) running, $(grep -c PENDING /scratch/js16012/tmp/bypass/q.txt) pending"
for k in clip_ diagev2_ oracle_ jointprec_ info_ _emp _fd3_ fixed2_resid; do echo "  $k: running $(grep -- "$k" /scratch/js16012/tmp/bypass/q.txt | grep -c RUNNING) pending $(grep -- "$k" /scratch/js16012/tmp/bypass/q.txt | grep -c PENDING)"; done
echo "== DOSE TEST"; python3 /scratch/js16012/tmp/bypass/clip_table.py 2>/dev/null | sed 's/57.99999999999999/58.0/g; s/56.00000000000001/56.0/g' | cut -c1-200
echo "== ORACLE (true future state as goal)"; python3 /scratch/js16012/tmp/bypass/oracle_table.py 2>/dev/null | cut -c1-240; for f in /scratch/js16012/tmp/reach/oracle/*/p4*/metrics.yaml; do [ -f $f ] && echo "  $(echo $f | sed 's#.*/oracle/##; s#/metrics.yaml##') $(grep success_rate $f | head -1)"; done
echo "== EMP / FIXED-RESID / HELD-3 evals"
for d in $H/results/*_emp_fd2 $H/results/*_emp_ts4?_fd2 $H/results/*fact_fixed2_resid*_fd2 $H/results/*l2o_rand_uni*_fd3 $H/results/*fact_uni_resid*_fd3 $H/results/l2o_fact_uni_resid*_fd2 $H/results/fourroom_l2o_fact_uni_*_fd2; do [ -d $d ] || continue; v=""; for p in $d/*_l2_seg/p4*; do f=$p/metrics.yaml; [ -f $f ] && v="$v $(grep success_rate $f | head -1 | awk '{printf "%.0f", $2}')"; done; [ -n "$v" ] && echo "  $(basename $d):$v"; done
echo "== emp training logs"; for f in $(ls -t /scratch/js16012/H-JEPA_official/logs/*_emp*.out 2>/dev/null | head -3); do echo "  $(basename $f): $(grep -E 'Epoch' $f | tail -1 | cut -c1-200)"; done
