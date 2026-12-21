#!/bin/bash
# Runs ONE diagnostic as an extra step inside a running allocation (compute node).  usage: step_run.sh qviz ENV | psq ENV ARM | ps ENV ARM
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa; PY="/scratch/js16012/envs/hjepa/bin/python -W ignore"; D=$HJEPA_HOME/results/diag
echo "step $* on $(hostname) at $(date +%H:%M:%S)"
case $1 in
  qviz) [ -s $D/qviz_$2.json ] && { echo already there; exit 0; }; p=""; [ $2 = fourroom ] && p=fourroom_
        QV_QUICK=1 $PY diag_qviz.py $2 ${p}l2o_fixed2 ${p}l2o_rand_uni || { echo SMOKE FAILED; exit 1; }; $PY diag_qviz.py $2;;
  psq)  LM_QUICK=1 $PY diag_planspread.py $2 $3;;
  snx)  grep -qs '"complete": "split"' $D/startnoise_$2_x__$3.json && { echo already complete; exit 0; }; SN_SPLIT=1 SN_PART=C $PY diag_startnoise.py $2 x__$3 $3;;
  ps)   grep -qs '"complete": true' $D/planspread_$2__$3.json && { echo already complete; exit 0; }; $PY diag_planspread.py $2 $3;;
esac
echo "step $* ended rc=$? at $(date +%H:%M:%S)"
