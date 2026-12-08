import numpy as np, json
auc=np.array([[92,89,56,52],[89,71,83,62],[70,78,78,51]],float)-50
size=np.array([[26,24,20,17],[0.77,1.15,0.43,0.62],[69,59,5,1]],float)
fixabs=np.array([[1.02-0.81,1.23-0.51,1.19-0.68,1.04-0.78],[0.77-0.68,1.11-0.95,0.43-0.30,0.62-0.39],[68,58,0,1]],float)
fixrel=np.array([[1-0.81/1.02,1-0.51/1.23,1-0.68/1.19,1-0.78/1.04],[1-0.68/0.77,1-0.95/1.11,1-0.30/0.43,1-0.39/0.62],[68/69,58/59,0,0]],float)
cos=lambda a,b: float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
pear=lambda a,b: float(np.corrcoef(a,b)[0,1])
out={}
for nm,P in [('AUC-50',auc),('size',size)]:
    for fn,Fx in [('abs',fixabs),('rel',fixrel)]:
        print(nm,'x fix',fn); out[f'{nm}|{fn}']=[[cos(P[i],Fx[j]) for j in range(3)] for i in range(3)]
        for i in range(3): print('   cos',[round(cos(P[i],Fx[j]),2) for j in range(3)],'  pearson',[round(pear(P[i],Fx[j]),2) for j in range(3)])
print('rel',np.round(100*fixrel))
rng=np.random.default_rng(0); x=rng.random((200000,4)); y=rng.random((200000,4)); c=(x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1); print('chance cosine, two random positive 4-vectors: mean %.2f, 95th pct %.2f'%(c.mean(),np.quantile(c,.95)))
json.dump(out,open('/scratch/js16012/tmp/bypass/cosmap.json','w'))
