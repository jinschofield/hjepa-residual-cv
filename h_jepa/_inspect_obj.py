import torch,sys,inspect
m=torch.load(sys.argv[1],map_location="cpu",weights_only=False)
print("children:", [n for n,_ in m.named_children()]); print("attrs:", [a for a in vars(m) if not a.startswith("_")][:40])
print(inspect.getsource(m.get_level))
for a in ("levels","jepas","level_list","models"):
    if hasattr(m,a): v=getattr(m,a); print(a, type(v).__name__, len(v))
