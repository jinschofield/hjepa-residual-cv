import json,glob,numpy as np
H='/scratch/js16012/hjepa_home'; S3=['','_ts43','_ts44']; KS=['k1','k1.1','k1.25','k1.5','k2','k3','k4']; out={}
for env,p in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    AK=json.load(open(f'{H}/results/diag/anchor_k_{env}.json')); W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    def curve(b):
        v=[AK[f'{env}/{p}{b}{s}'] for s in S3 if f'{env}/{p}{b}{s}' in AK]
        return [round(float(np.mean([q[f'disp_{k}_median'] for q in v])),2) for k in KS] if v else None
    def w(b,who,key='wall_off_true',reg='m4'):
        v=[W[f'{p}{b}{s}'][reg][who][key]['median'] for s in S3 if f'{p}{b}{s}' in W]
        return round(float(np.mean(v)),2) if v else None
    a,b_=curve('l2o_rand_uni'),curve('l2o_fact_uni_resid'); nd=curve('l2o_rand_uni_nd'); fx=curve('l2o_fixed2')
    print(f"== {env}  imagined move at push {KS}")
    print('   no residual ',a); print('   residual    ',b_); print('   ratio       ',[round(y/x,2) for x,y in zip(a,b_)])
    print('   fixed       ',fx,'\n   var, no loss',nd,'\n   var + loss  ',a)
    print(f"   W with REAL actions: no residual {w('l2o_rand_uni','real')} residual {w('l2o_fact_uni_resid','real')} | W with PLANNER's actions: {w('l2o_rand_uni','search')} -> {w('l2o_fact_uni_resid','search')}")
    print(f"   first waypoint, real actions: {w('l2o_rand_uni','real','w1_off_true','m2')} -> {w('l2o_fact_uni_resid','real','w1_off_true','m2')} | planner: {w('l2o_rand_uni','search','w1_off_true','m2')} -> {w('l2o_fact_uni_resid','search','w1_off_true','m2')}")
    out[env]=dict(nores=a,res=b_,fixed=fx,nd=nd,w_real=[w('l2o_rand_uni','real'),w('l2o_fact_uni_resid','real')],w_plan=[w('l2o_rand_uni','search'),w('l2o_fact_uni_resid','search')])
json.dump(out,open('/scratch/js16012/tmp/bypass/hinge.json','w'))
