import h5py, numpy as np, sys
src, dst = sys.argv[1], sys.argv[2]
with h5py.File(src, "r") as f, h5py.File(dst + ".part", "w") as g:
    for k in f.keys():
        if k == "pixels": continue
        g.create_dataset(k, data=f[k][:]); print(k, f[k].shape, f[k].dtype)
    for k, v in f.attrs.items(): g.attrs[k] = v
import os; os.replace(dst + ".part", dst); print("written", dst, os.path.getsize(dst) / 1e6, "MB")
