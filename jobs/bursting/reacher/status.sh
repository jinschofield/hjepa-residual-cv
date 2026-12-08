#!/bin/bash
# One-screen status. Works inside the container (reads files only).
L=/scratch/js16012/H-JEPA_official/logs; H=/scratch/js16012/hjepa_home
echo "== base model"; f=$(ls -t $L/tr_reacher_hjepa_l2_*.out 2>/dev/null | head -1); [ -n "$f" ] && tail -c 2000 "$f" | tr '\r' '\n' | grep -E "Epoch|epoch|rc=|rror|RENDER|cuda|GPU_FAIL" | tail -4 | cut -c1-200; ls $H/ckpts/reacher/reacher_hjepa_l2/seed42/DONE 2>/dev/null
echo "== results (planner seeds 42 43 44)"; grep -h "^RESULT" $L/ev_reacher_*.out 2>/dev/null | sort -u
echo "== top levels"; for f in $(ls -t $L/sw_reacher_*.out 2>/dev/null | head -2); do grep -E "Epoch|rc=|rror" $f | tail -3 | cut -c1-160; done; ls $H/ckpts/reacher/*/seed42/DONE 2>/dev/null
echo "== errors"; grep -l -E "Traceback|GPU_FAIL|CUDA out of memory|rc=1" $L/*reacher*.out 2>/dev/null | head; echo "GL: $(grep -h "^GL:" $L/*reacher*.out 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
echo "== diagnostics"; grep -h "^DIAG" $L/diag_reacher_*.out 2>/dev/null | sort -u
