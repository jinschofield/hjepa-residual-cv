"""Merge results/diag/lenaxis2_<env>_l__<arm>.json into lenaxis2_<env>_l.json and print the tables for lenaxis_prediction_dec6.md."""
import json, glob, os, statistics as st
H = "/scratch/js16012/hjepa_home/results/diag"
def fm(x): return "  -  " if x is None else f"{x:5.2f}"
for env in ("ant", "fourroom"):
    rep = {}
    for f in sorted(glob.glob(f"{H}/lenaxis2_{env}_l__*.json")): rep.update(json.load(open(f)))
    json.dump(rep, open(f"{H}/lenaxis2_{env}_l.json", "w"), indent=1)
    print(f"## {env}: {len(rep)} arms, complete: {[a for a in rep if rep[a].get('complete')]}")
    for a, r in rep.items():
        nm = a.replace("fourroom_", "").replace("l2o_", ""); D = r["D0"]
        print(f"{nm:18s} D  dprime {r['dprime']:6.2f} gap/std {r['gap_rms_std']:.2f} ell_qm {r['ell_queue_mean']:.2f} step_qm {r['step_queue_mean']:.2f} | "
              + " | ".join(f"L{L}: real {D[L]['real']:.2f} imag_fd2 {D[L]['imag_fd2']:.2f} imag_own {D[L]['imag_own']:.2f} step_mu {D[L]['step_mu']:.2f} head {fm(D[L]['head_acc'])} ncm {D[L]['ncm_acc']:.2f}" for L in sorted(D)))
        for c, o in r.get("T", {}).items():
            hd = o.get("start_head") or {}; nc = o["start_ncm"]
            print(f"{nm:18s} {c:5s} start_step {o['start_step']:.2f} (all {o['start_step_all']:.2f}) found_step {o['found_step']:.2f} start_left {o['start_left']:.2f} left {o['left']:.2f} arrive {o['arrive']:.2f} arrive_end {o['arrive_end']:.2f} "
                  f"ell {o['start_ell_all']:.2f}>{o['found_ell']:.2f} ncm {'/'.join(f'{nc[k]:.2f}' for k in sorted(nc))} head {'/'.join(f'{hd[k]:.2f}' for k in sorted(hd)) if hd else '-'}")
    for grp, sel in (("length loss", lambda a: "_nd" not in a), ("control", lambda a: "_nd" in a)):
        arms = [a for a in rep if sel(a) and rep[a].get("complete")]
        if not arms: continue
        print(f"-- {env} {grp} seed means (range), n={len(arms)}")
        for c in rep[arms[0]]["T"]:
            row = []
            for k in ("start_step", "start_step_all", "found_step", "arrive", "left"):
                v = [rep[a]["T"][c][k] for a in arms]; row.append(f"{k} {st.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})")
            print(f"   {c:5s} " + "  ".join(row))
        for L in ("1", "2", "3"):
            row = []
            for k in ("real", "imag_fd2", "imag_own", "step_mu"):
                v = [rep[a]["D0"][L][k] for a in arms]; row.append(f"{k} {st.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})")
            print(f"   D0 L{L} " + "  ".join(row))
