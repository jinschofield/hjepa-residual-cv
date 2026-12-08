s=open('diag_anchor.py').read()
a='''        for name, scale in (("on", 1.0), ("x2", 2.0), ("x4", 4.0)):
            d = []
            for s in range(S):
                idx = torch.randint(0, len(a), (A,)); aa = mu + scale * (a[idx] - mu); d.append((step(h0[s][None].expand(A, -1), aa) - h0[s]).norm(dim=-1) / med)
            d = torch.stack(d); r[f"disp_{name}_median"] = float(d.median()); r[f"disp_{name}_p95"] = float(d.quantile(0.95)); r[f"disp_{name}_max"] = float(d.max())'''
assert s.count(a)==1
b='''        sd = a.std(0); lo, hi = a.quantile(0.02, 0), a.quantile(0.98, 0); r["real_dist_to_mean_over_std"] = float(((a - mu).norm(dim=1) / sd.norm()).mean()); r["real_sat_frac"] = float((((a - (lo + hi) / 2) / ((hi - lo) / 2)).abs() > 0.95).float().mean())
        def probe(name, make):
            d = []
            for s in range(S):
                idx = torch.randint(0, len(a), (A,)); d.append((step(h0[s][None].expand(A, -1), make(a[idx])) - h0[s]).norm(dim=-1) / med)
            d = torch.stack(d); r[f"disp_{name}_median"] = float(d.median()); r[f"disp_{name}_p95"] = float(d.quantile(0.95))
        for k in (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0): probe(f"k{k:g}", lambda x, k=k: mu + k * (x - mu))
        probe("box", lambda x: lo + (hi - lo) * torch.rand_like(x))
        def sat(x, p):
            m_ = torch.rand_like(x) < p; edge = torch.where(torch.rand_like(x) < 0.5, lo.expand_as(x), hi.expand_as(x)); return torch.where(m_, edge, x)
        for p_ in (0.25, 0.5, 0.75): probe(f"sat{p_:g}", lambda x, p_=p_: sat(x, p_))'''
s=s.replace(a,b); c='out = f"{H}/results/diag/anchor.json"'; assert s.count(c)==1; s=s.replace(c,'out = f"{H}/results/diag/anchor_k_{env}.json"')
open('diag_anchor_k.py','w').write(s)
import ast; ast.parse(s); print('written ok')
