#!/bin/bash
# Dec 8. Reads files only. Run: ssh NODE 'bash /scratch/js16012/burst_antood/jobs/antood_check.sh'
H=/scratch/js16012/hjepa_home; E=/scratch/js16012/H-JEPA_official/h_jepa
chk(){ if [ -f "$1" ]; then s=$(stat -L -c %s "$1"); [ "$s" = "$2" ] && echo "ok      $1" || echo "WRONG SIZE ($s, Torch has $2)  $1"; else echo "MISSING $1"; fi; }
echo "== node $(cat /proc/sys/kernel/hostname)  $(date '+%F %T')"
echo "== models"; chk $H/ckpts/ant/l2o_fixed2_fd2/seed42/l2o_fixed2_fd2_object.ckpt 95459807; chk $H/ckpts/ant/l2o_fact_uni_resid_fd2/seed42/l2o_fact_uni_resid_fd2_object.ckpt 95872015; chk $H/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt 94566152
for m in l2o_fixed2_fd2 l2o_fact_uni_resid_fd2 ant_hjepa_l2; do chk $H/ckpts/ant/$m/seed42/normalizer.pt 3071; done
echo "== task files"; chk $E/assets/eval_trajs/ood_pieces/ant_cells6_n50.pt 301637069; chk $E/assets/eval_trajs/ood_pieces/ant_cells9_n50.pt 453791437
echo "== configs"; for c in ant_l2_seg ant_flat ant_l2_seg_c6 ant_l2_seg_c9 ant_flat_c6 ant_flat_c9; do [ -f $E/config/eval/$c.yaml ] && echo "ok      $c.yaml" || echo "MISSING $c.yaml"; done
echo "== shared job settings: $([ -f /scratch/js16012/burst_reacher/jobs/common.sh ] && echo "common.sh present" || echo "common.sh MISSING")"
echo "== results already present"; ls -d $H/results/{l2o_fixed2_fd2,l2o_fact_uni_resid_fd2}/ant_l2_seg_c?_burst/p4? $H/results/ant_hjepa_l2/ant_flat_c?_burst/p4? 2>/dev/null || echo none
if command -v /opt/slurm/bin/sacct >/dev/null; then for A in csci_ga_2271-2026fa ds_ga_1008_002-2026fa; do /opt/slurm/bin/sacct -u $USER -A $A -S 2026-09-01 -X -n -P -o ElapsedRaw,AllocTRES | awk -F"|" -v a=$A '{g=0; if (match($2,/gres\/gpu=[0-9]+/)) g=substr($2,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "%s: %.1f GPU-hours used of 300\n", a, s/3600}'; done; fi
