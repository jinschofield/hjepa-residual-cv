import yaml,glob,numpy as np
H='/scratch/js16012/hjepa_home/results/'
for pat in ['ant_lewm/ant_flat','fourroom_hjepa_l2/smoke_far','fourroom_hjepa_l2/cpu_flat_c3','fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg','fourroom_l2o_fact_uni_resid_fd2/cpu_c3','fourroom_l2o_fixed2_fd2/fourroom_l2_seg','l2o_fact_uni_resid_fd2/ant_l2_seg','l2o_fact_uni_resid_fd2/ant_l2_seg_d5','l2o_fact_uni_resid_fd2/ant_l2_seg_d7','l2o_fixed2_fd2/ant_l2_seg']:
    S=[];O=[];R=[];B=None
    for f in sorted(glob.glob(H+pat+'/p4*/metrics.yaml')):
        m=yaml.safe_load(open(f)); R.append(m.get('success_rate'))
        s=np.array([np.nan if x is None else x for x in m.get('steps_to_success',[])],float); S.append(s[np.isfinite(s)])
        o=np.array(m.get('loaded_eval_original_lengths',[]) or [],float); O.append(o)
        try: B=[l.split(':')[1].strip() for l in open(f.replace('metrics.yaml','eval_config.yaml')) if 'eval_budget' in l][0]
        except Exception: pass
    if not S: print(pat,'none'); continue
    s=np.concatenate(S); o=np.concatenate(O) if len(O) and O[0].size else np.array([np.nan])
    print(f"{pat:50s} success {R} budget {B} | expert length median {np.nanmedian(o):.0f} | steps to success (successes only, n {s.size}): median {np.median(s) if s.size else float('nan'):.0f} p90 {np.quantile(s,.9) if s.size else float('nan'):.0f} max {s.max() if s.size else float('nan'):.0f}")
