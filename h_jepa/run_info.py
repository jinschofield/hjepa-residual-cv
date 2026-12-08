"""Run diag_info.measure over an inventory of checkpoints (one shard of it), caching each embedding cache once.
Inventory line: env<TAB>ckpt<TAB>cache<TAB>level<TAB>held<TAB>tag.   usage: run_info.py <inventory> <shard> <nshards> <outdir>"""
import sys, os, json, time, traceback, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from diag_info import measure
inv, shard, nsh, outdir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; os.makedirs(outdir, exist_ok=True)
rows = [l.rstrip("\n").split("\t") for l in open(inv) if l.strip() and not l.startswith("#")]
rows = [r for i, r in enumerate(rows) if i % nsh == shard]; rows.sort(key=lambda r: r[2])              # group by cache
dev = "cuda" if torch.cuda.is_available() else "cpu"; cur, cache = None, None
for env, ck, cpath, level, held, tag in rows:
    out = f"{outdir}/{tag}.json"
    if os.path.exists(out): continue
    t0 = time.time()
    try:
        if cpath != cur: cache = Cache(cpath, dev); cur = cpath
        m = torch.load(ck, map_location="cpu", weights_only=False).to(dev).eval(); jepa = m.get_level(int(level))
        res = measure(jepa, cache, int(held)); res.update(env=env, ckpt=ck, cache=cpath, level=int(level), tag=tag)
        json.dump(res, open(out, "w"), indent=1); print(f"{tag}: {time.time() - t0:.0f}s mi_pred1 {res['mi_pred1']:.1f} cmi1 {res['cmi1']:.1f} infonce1 {res['infonce1']:.2f}", flush=True)
        del m, jepa; torch.cuda.empty_cache()
    except Exception as ex:
        json.dump({"tag": tag, "env": env, "ckpt": ck, "error": repr(ex)}, open(f"{outdir}/{tag}.err.json", "w")); print(f"{tag}: ERROR {ex!r}", flush=True); traceback.print_exc()
print("shard done", flush=True)
