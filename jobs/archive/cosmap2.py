import numpy as np
size=np.array([[1.02,1.23,1.19,1.04],[0.77,1.11,0.43,0.62],[0.694,0.586,0.048,0.005]])
fix=np.array([[21,59,43,25],[12,14,30,37],[98,99,0,0]],float)
cos=lambda a,b: float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
print('cosine, failure size (rows) x share removed (cols)')
for i in range(3): print('  ',[round(cos(size[i],fix[j]),2) for j in range(3)])
ln=size/size.max(1,keepdims=True); fn=fix/fix.max(1,keepdims=True)
print('cell by cell 1-|l-f| (row-normalised)'); print(np.round(1-np.abs(ln-fn),2))
print('removed in absolute units'); print(np.round(size*fix/100,2))
