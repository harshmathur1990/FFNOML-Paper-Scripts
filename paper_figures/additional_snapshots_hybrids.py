"""Hybrid H I populations of nw072100 695 for Forward.jl in ML mode, to separate the H-alpha line-opacity and
source-function errors of the FFNO (as Table 3 does for nw072100 481): S fix, the FFNO populations with
n_3 = n_2,FFNO (n_3/n_2)_Multi3D (FFNO opacity, Multi3D source function); O fix, the FFNO populations with
n_2 = n_2,Multi3D and n_3 = n_2,Multi3D (n_3/n_2)_FFNO (Multi3D opacity, FFNO source function). Each is written as
output_3D_sim_s5_nw072100_695m3d<tag>_FFNO3D_H.hdf5 next to the FFNO file, with bifrost_data/nw072100/695m3d<tag>
linking the mesh and atmosphere, for `Forward.jl --predname nw072100_695m3d<tag>` (FFNOML_FORWARD_MODE=ml).
usage: python additional_snapshots_hybrids.py"""
import os

import h5py
import numpy as np

B = "/mn/stornext/d9/data/harshm/data/"
M = B + "ffnoml/analysis/additional_snapshots/training_FFNO3D_zscale_expand_lognlte/"
SNAP = B + "bifrost_data/nw072100/695m3d/"
POP = "/mn/stornext/d19/RoCS/viggoh/3d/nw072100_alt/thick/h/695/out_pop"

with h5py.File(M + "output_3D_sim_s5_nw072100_695m3d_FFNO3D_H.hdf5", "r") as f:
    ffno = f["nlte_populations"][...]                                  # [x, y, z, level], m^-3
nx, ny, nz, _ = ffno.shape
multi3d = np.memmap(POP, dtype="<f4", mode="r")[: 6 * nz * ny * nx].reshape(6, nz, ny, nx)   # NLTE, cm^-3

for tag in ("Sfix", "Ofix"):
    out = ffno.copy()
    for k in range(nz):
        n2m = multi3d[1, k].T.astype(np.float64) * 1e6                 # [x, y], m^-3
        n3m = multi3d[2, k].T.astype(np.float64) * 1e6
        n2f, n3f = ffno[:, :, k, 1].astype(np.float64), ffno[:, :, k, 2].astype(np.float64)
        if tag == "Sfix":
            out[:, :, k, 2] = n2f * (n3m / n2m)
        else:
            out[:, :, k, 1] = n2m
            out[:, :, k, 2] = n2m * (n3f / n2f)
    with h5py.File(M + f"output_3D_sim_s5_nw072100_695m3d{tag}_FFNO3D_H.hdf5", "w") as g:
        g["nlte_populations"] = out
    d = B + f"bifrost_data/nw072100/695m3d{tag}/"
    os.makedirs(d, exist_ok=True)
    for name in ("mesh", "atm3d"):
        if not os.path.lexists(d + name):
            os.symlink(SNAP + name, d + name)
    print(tag, "written", flush=True)
