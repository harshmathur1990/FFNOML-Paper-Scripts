"""Check a dataset of build_datasets.py against zaug's of the same role (training or validation): the same normalization,
zaug's groups unchanged (one group per snapshot: zaug's come first under the same names, bit for bit, the new
snapshots' after them), the per-scale weights those of the whole new file, and every value of every group finite.
The weights (1 / number of patches of a scale, mean 1 over the file) change with every snapshot added, so they are
recomputed from the new file's scales instead of compared with zaug's.
usage: python verify_datasets.py NEW.hdf5 ZAUG.hdf5"""
import sys

import h5py
import numpy as np

new, old = (h5py.File(p, "r") for p in sys.argv[1:3])
print(f"new: {sys.argv[1]}\n  N {new.attrs['N']}, {new.attrs['n_patch_datasets']} groups; zaug: N {old.attrs['N']}, "
      f"{old.attrs['n_patch_datasets']} groups")
bad = 0
for k in ("mean_X", "std_X", "mean_Y", "std_Y"):
    same = np.array_equal(new[k][()], old[k][()])
    bad += not same
    print(f"  {k}: {'same as zaug' if same else 'DIFFERS'}")


def groups(f):
    return [k for k in f if isinstance(f[k], h5py.Group)]


gn, go = groups(new), groups(old)
scales = np.concatenate([new[k]["scale"][()] for k in gn])
counts = dict(zip(*np.unique(scales, return_counts=True)))
w = np.array([1.0 / counts[c] for c in scales]) * len(scales)
w /= w.mean()
same = np.allclose(np.concatenate([new[k]["weights"][()] for k in gn]), w, rtol=1e-5, atol=0)
bad += not same
print(f"  weights: {'those of the new file' if same else 'NOT those of the new file'}; patches per scale "
      f"{[int(counts[c]) for c in sorted(counts)]}")
for k in gn:
    g = new[k]
    n = g.attrs["N"]
    line = f"  {k}: D {g.attrs['D']}, {n} patches, scales {np.bincount(g['scale'][()])[1:].tolist()}"
    if k in go:
        o = old[k]
        same = g.attrs["D"] == o.attrs["D"] and n == o.attrs["N"] and all(
            np.array_equal(g[a][()], o[a][()]) for a in o if a != "weights")
        bad += not same
        line += f"; zaug's: {'unchanged' if same else 'DIFFERS'}"
    else:
        line += "; new snapshot"
    finite = True
    for a in ("inputs", "targets", "log_lte_populations", "z_scale"):
        for i in range(0, n, 32):
            if not np.isfinite(g[a][i:i + 32]).all():
                finite = False
    bad += not finite
    print(line + f"; all finite: {finite}", flush=True)
missing = [k for k in go if k not in gn]
bad += bool(missing)
print(f"zaug groups missing from the new file: {missing}" if missing else "every zaug group is there")
print("OK" if not bad else f"{bad} PROBLEM(S)")
sys.exit(bool(bad))
