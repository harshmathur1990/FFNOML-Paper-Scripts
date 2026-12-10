"""FFNO H I populations of nw072100 695 and sw072050 70 for Forward.jl in ML mode, so that the appendix compares FFNO
and Multi3D H-alpha from the same code, grid and heights. The populations are those of the FFNOInversion forward runs
on the Multi3D grids (outputs/forward_atmosphere_z.h5, zaug checkpoints, population mesh off), whose columns and
heights are those of the Forward.jl reference inputs (make_additional_snapshot_inputs.py): nw072100_695m3d (360 x 360 x
868) and sw072050_70m3d (720 x 720 x 668). Written as output_3D_sim_s5_<name>_FFNO3D_H.hdf5 (nlte_populations
[x, y, z, level], m^-3, the pipeline's layout) in the model directory of FFNOML_RUN_DIR = analysis/additional_snapshots.
usage: python make_additional_snapshot_ffno_pops.py [name ...] (default: both)"""
import os
import sys

import h5py
import numpy as np

B = "/mn/stornext/d9/data/harshm/data/"
OUT = B + "ffnoml/analysis/additional_snapshots/training_FFNO3D_zscale_expand_lognlte/"
# name: (FFNO forward run, Forward.jl snapshot directory)
RUNS = {
    "nw072100_695m3d": ("runtime/forward_nw072100_695m3d_cpu_20261208", "nw072100/695m3d"),
    "sw072050_70m3d": ("runtime/forward_sw072050_70m3d_cpu_20261208", "sw072050/70m3d"),
}


def read_mesh(path):
    f = open(path).read().split()
    nx = int(f[0]); x = f[1:1 + nx]
    ny = int(f[1 + nx]); y = f[2 + nx:2 + nx + ny]
    nz = int(f[2 + nx + ny]); z = f[3 + nx + ny:3 + nx + ny + nz]
    return x, y, z


os.makedirs(OUT, exist_ok=True)
for name, (run, snap) in RUNS.items():
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    x, y, z = read_mesh(B + "bifrost_data/" + snap + "/mesh")
    zc = np.array(z, float) / 100.0                                   # cm -> m
    with h5py.File(B + "ffnoml/" + run + "/outputs/forward_atmosphere_z.h5", "r") as f:
        zf = f["z_m"][:]
        iz = np.array([int(np.argmin(np.abs(zf - v))) for v in zc])
        assert np.abs(zf[iz] - zc).max() < 1.0, "a mesh height is not one of the FFNO run's"
        assert np.allclose(f["x_m"][:], np.array(x, float) / 100.0, atol=1.0), "FFNO columns do not match the mesh"
        pops = f["populations/H"]                                     # [x, y, z, level], m^-3
        out = np.empty((len(x), len(y), len(z), pops.shape[3]), np.float32)
        for i in range(len(x)):
            out[i] = pops[i][:, iz, :]
    with h5py.File(OUT + f"output_3D_sim_s5_{name}_FFNO3D_H.hdf5", "w") as g:
        g["nlte_populations"] = out
    print(name, out.shape, "written", flush=True)
