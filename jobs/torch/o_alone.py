exec(open("weight_r2.py").read().split('print("one shared')[0].replace("print(f\"{name} n=","pass #"))
rk=lambda x: np.argsort(np.argsort(x)).astype(float)
for n,(S,zE,zO) in D.items(): print(f"{n} n={len(S)}: -O alone r {np.corrcoef(S,-zO)[0,1]:+.2f} R2 {r2(S,zO):.2f} rho {np.corrcoef(rk(S),rk(-zO))[0,1]:+.2f} LOO {loo(S,zO[:,None]):.2f}")
