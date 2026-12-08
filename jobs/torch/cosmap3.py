import numpy as np
size=np.array([[1.02,1.23,1.19,1.04],[0.77,1.11,0.43,0.62],[0.694,0.586,0.048,0.005]])
fix=np.array([[21,59,43,25],[12,14,30,37],[98,99,0,0]],float)
print('pearson (mean removed first)')
for i in range(3): print('  ',[round(float(np.corrcoef(size[i],fix[j])[0,1]),2) for j in range(3)])
rng=np.random.default_rng(0); x=rng.random((200000,4)); y=rng.random((200000,4))
c=(x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1); print('cosine of unrelated positive rows: mean %.2f, 5th %.2f, 95th %.2f'%(c.mean(),np.quantile(c,.05),np.quantile(c,.95)))
xc=x-x.mean(1,keepdims=True); yc=y-y.mean(1,keepdims=True); p=(xc*yc).sum(1)/np.linalg.norm(xc,axis=1)/np.linalg.norm(yc,axis=1); print('pearson of unrelated rows: mean %.2f, 95th %.2f'%(p.mean(),np.quantile(p,.95)))
