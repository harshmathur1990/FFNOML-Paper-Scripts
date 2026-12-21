# Inputs for reproducing the paper's RH 1.5D Stokes (ApJL 987 L39) with FFNOML, on a subset of columns.
# Atmosphere: the RH input atmosphere (BIFROST_en024048_hion_0_504_0_504.nc), depth points 0-466 as RH/MULTI3D used,
# every STRIDE-th column in x and y. Given populations: H from the supplementary MULTI3D sublevel populations summed to
# n = 1-3 (n = 4, 5 and protons from the atmosphere file; no line here uses them), Ca II from the paper's 1.5D RH Ca II
# populations (5 levels, Ca III zero). Reference: RH's IQUV at the same columns.
import sys, h5py, numpy as np

R = "/mn/stornext/d9/data/harshm/data/ffnoml/stokes_reference/en024048_hion_multi3d_rh_stokes/"
OUT = sys.argv[1]
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 16
ATMOSPHERE_ONLY = len(sys.argv) > 3 and sys.argv[3] == "atmosphere"   # the full grid for the FFNO run needs only the atmosphere
NZ = 467
cols = np.arange(0, 504, STRIDE)
n = len(cols)
ix = np.ix_(cols, cols)

atm = h5py.File(R + "BIFROST_en024048_hion_0_504_0_504.nc", "r")
sup = h5py.File(R + "BIFROST_en024048_hion_0_504_0_504_supplementary_outputs_multi3d_pops_pb_rates.nc", "r")
ca = h5py.File(R + "BIFROST_en024048_hion_0_504_0_504_supplementary_outputs_multi3d_pops_pb_rates_ca_2.nc", "r")

def cube(ds):            # (t, x, y, z) -> (x, y, z) on the subset
    return ds[0, cols[0]:cols[-1] + 1:STRIDE, cols[0]:cols[-1] + 1:STRIDE, :NZ].astype(np.float64)

def levels(ds):          # (t, l, x, y, z) -> (l, x, y, z)
    return ds[0, :, cols[0]:cols[-1] + 1:STRIDE, cols[0]:cols[-1] + 1:STRIDE, :NZ].astype(np.float64)

def numpy_tzyx(a):       # (x, y, z) -> (1, z, y, x): NumPy order of the Julia (x, y, z, time) FFNOML reads with storage_order = "python"
    return np.ascontiguousarray(a.transpose(2, 1, 0)[None])

dx = 48e3 * STRIDE   # the nc x dataset is all zeros; the 504 x 504 grid has 48 km spacing
z = cube(atm["z"])
with h5py.File(f"{OUT}/atmosphere.h5", "w") as f:
    f["z_m"] = np.median(z.reshape(-1, NZ), axis=0)
    f["z_columns_m"] = numpy_tzyx(z)
    f["x_m"] = np.arange(n) * dx
    f["y_m"] = np.arange(n) * dx
    for name, src in [("temperature", "temperature"), ("vx", "velocity_x"), ("vy", "velocity_y"), ("vz", "velocity_z"),
                      ("Bx", "B_x"), ("By", "B_y"), ("Bz", "B_z"), ("ne", "electron_density")]:
        f[name] = numpy_tzyx(cube(atm[src]))
    hp = levels(atm["hydrogen_populations"])                       # (6, x, y, z)
    f["hydrogen_populations"] = np.ascontiguousarray(hp.transpose(0, 3, 2, 1)[None])   # (1, level, z, y, x)
    f.attrs["source"] = "BIFROST_en024048_hion_0_504_0_504.nc, depth 0-466, columns 0::%d in x and y" % STRIDE
    f.attrs["columns"] = cols

if ATMOSPHERE_ONLY:
    sys.exit(0)

# populations/<species>: Julia (level, z, y, x), i.e. NumPy (x, y, z, level)
p = levels(sup["populations"])                                     # 9 sublevels: 1s; 2p1, 2s, 2p3; 3p1, 3s, 3d3, 3p3, 3d5
h = np.stack([p[0], p[1:4].sum(0), p[4:9].sum(0), hp[3], hp[4], hp[5]])
c = levels(ca["populations"])
c = np.concatenate([c, np.zeros_like(c[:1])])
with h5py.File(f"{OUT}/given_populations.h5", "w") as f:
    f["populations/H"] = np.ascontiguousarray(h.transpose(1, 2, 3, 0))
    f["populations/CA"] = np.ascontiguousarray(c.transpose(1, 2, 3, 0))

with h5py.File(f"{OUT}/rh_reference.h5", "w") as f:
    for name, src, wave in [("halpha", sup["profiles_H"], sup["wave_H"]), ("ca8542", ca["profiles_CA"], ca["wave_CA"]),
                            ("fe6173", ca["profiles_FE"], ca["wave_FE"])]:
        f[f"{name}/stokes"] = src[0, cols[0]:cols[-1] + 1:STRIDE, cols[0]:cols[-1] + 1:STRIDE, :, :]   # (x, y, λ, S), SI
        f[f"{name}/wavelength_angstrom"] = wave[:]
    for name, src in [("halpha_a_voigt", sup["a_voigt"]), ("halpha_eta_c", sup["eta_c"]), ("ca_a_voigt", ca["a_voigt"]),
                      ("ca_eta_c", ca["eta_c"])]:
        f[name] = levels(src)                                       # (line, x, y, z)
    f.attrs["columns"] = cols
print("columns", n, "x", n, "dx", dx)
