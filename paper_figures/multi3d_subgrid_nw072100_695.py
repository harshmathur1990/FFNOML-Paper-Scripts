# Paper appendix (app:additional): nw072100 snapshot 695 on the 240 x 240 x 450 grid of the Betzy Multi3D H I run (every third
# native column, the 450 native heights from -1.0 to 12.5 Mm; make_multi3d_subgrid_inputs.py), with the model atom and solver
# settings of the training references (atom.h6_tiago2, solver 2), the original Multi3D: 400 iterations, then a restart
# (useoldn, useoldopac, useoldrad = 1) for 500 more.
# Multi3D populations: output/out_pop of the restarted run (NLTE = final storage/n, LTE, totn), copied to
# bifrost_data/nw072100/695sub3/H/out_pop; FFNO populations: FFNOInversion forward run on the same grid
# (runtime/forward_nw072100_695sub3_cpu_20261209). H-alpha: Forward.jl from both (analysis/multi3d_subgrid/forward.sh), line core
# at index 50 of the 101-point grid and I_wing the mean Multi3D intensity at index 100 (+818 km/s), as for Table 2; r is the
# pixel correlation of the line-core-to-far-wing intensity ratio, each map divided by its own far wing pixel by pixel, as for
# Table 3 (0.788 for nw072100 481).
# Ca II: Betzy Multi3D run on the same grid with the atom and settings of the nw072100 481 Ca II run (atom.ca2, all useold* = 0),
# converged at iteration 225; output/out_pop copied to bifrost_data/nw072100/695sub3/CA/out_pop. Ca II 8542 from both with
# forward.sh (ATOM=CA): line core at index 50, I_wing at index 100 (+1627 km/s).
import h5py, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/mn/stornext/d9/data/harshm/data/"
G = D + "ffnoml/analysis/multi3d_subgrid/"
OUT = "/mn/stornext/d9/data/harshm/FNOML-Paper/images/nw072100_695_linecore.pdf"
DX = 0.3                                                                             # Mm

f = open(D + "bifrost_data/nw072100/695sub3/mesh").read().split()
nx = int(f[0]); ny = int(f[1 + nx]); nz = int(f[2 + nx + ny]); z = np.array(f[3 + nx + ny:3 + nx + ny + nz], float) / 1e8
m = np.fromfile(D + "bifrost_data/nw072100/695sub3/H/out_pop", "<f4", count=6 * nz * ny * nx).reshape(6, nz, ny, nx).astype(float)
with h5py.File(D + "ffnoml/runtime/forward_nw072100_695sub3_cpu_20261209/outputs/forward_atmosphere_z.h5") as h:
    assert np.allclose(h["z_m"][:] / 1e6, z, atol=1e-3)
    p = np.transpose(h["populations/H"][:], (3, 2, 1, 0)) / 1e6                       # (level, z, y, x), cm^-3
d = np.abs(p - m) / m
print(f"delta: median {np.median(d):.3f} P10 {np.percentile(d, 10):.3f} P90 {np.percentile(d, 90):.3f}; per level "
      + " ".join(f"{np.median(d[l]):.3f}" for l in range(6)))
r32, r2 = np.log10((p[2] / p[1]) / (m[2] / m[1])), np.log10(p[1] / m[1])
for lo, hi in ((0.5, 1.3), (1.3, 3), (3, 6), (6, 12.5)):
    s = (z >= lo) & (z < hi)
    h32, h2 = (np.median(a[s].reshape(s.sum(), -1), axis=1) for a in (r32, r2))
    print(f"z {lo}-{hi} Mm, horizontal medians: log10 n3/n2 ratio {h32.min():+.2f} to {h32.max():+.2f}, "
          f"log10 n2 ratio {h2.min():+.2f} to {h2.max():+.2f}")
del p, m, d, r32, r2

m = np.fromfile(D + "bifrost_data/nw072100/695sub3/CA/out_pop", "<f4", count=6 * nz * ny * nx).reshape(6, nz, ny, nx).astype(float)
with h5py.File(D + "ffnoml/runtime/forward_nw072100_695sub3_cpu_20261209/outputs/forward_atmosphere_z.h5") as h:
    p = np.transpose(h["populations/CA"][:], (3, 2, 1, 0)) / 1e6                      # (level, z, y, x), cm^-3
d = np.abs(p - m) / m
print(f"Ca delta: median {np.median(d):.3f} P10 {np.percentile(d, 10):.3f} P90 {np.percentile(d, 90):.3f}; per level "
      + " ".join(f"{np.median(d[l]):.3f}" for l in range(6)))
for lo, hi in ((0.5, 1.3), (1.3, 3), (3, 6), (6, 12.5)):
    s = (z >= lo) & (z < hi)
    print(f"z {lo}-{hi} Mm, Ca delta median per level " + " ".join(f"{np.median(d[l, s]):.3f}" for l in range(6)))
del p, m, d

maps = []
for atom in ("H", "CA"):
    with h5py.File(G + f"training_FFNO3D_zscale_expand_lognlte/intensity_ml_nw072100_695sub3_FFNO3D_{atom}.h5") as h:
        X = h[f"{atom}/intensity"][...].astype(float)
    with h5py.File(G + f"IO/intensity_bifrost_nw072100_695sub3_{atom}.h5") as h:
        M = h[f"{atom}/intensity"][...].astype(float)
    x, m = X[..., 50], M[..., 50]
    iw = M[..., 100].mean()
    q25, q75 = np.percentile(m, [25, 75])
    print(f"{atom} line core: NMAE {100 * np.mean(np.abs(x - m)) / iw:.1f}% of I_wing, mean difference {100 * (x.mean() - m.mean()) / iw:+.1f}%, "
          f"r {np.corrcoef((x / X[..., 100]).ravel(), (m / M[..., 100]).ravel())[0, 1]:.3f}, "
          f"darkest quarter {100 * (x - m)[m < q25].mean() / iw:+.1f}%, brightest {100 * (x - m)[m > q75].mean() / iw:+.1f}%, "
          f"std ratio {x.std() / m.std():.2f}")
    mx, mm = X.mean((0, 1)), M.mean((0, 1))
    print(f"{atom} mean profile difference: {100 * (mx - mm).min() / iw:+.1f}% to {100 * (mx - mm).max() / iw:+.1f}% of I_wing")
    maps.append((x, m))

matplotlib.rc("font", size=8)
fig, ax = plt.subplots(2, 2, figsize=(5.0, 4.9), constrained_layout=True)
for i, ((x, m), line) in enumerate(zip(maps, (r"H$\alpha$", "Ca II 8542 Å"))):
    ext = [0, x.shape[0] * DX, 0, x.shape[1] * DX]
    vmin, vmax = np.percentile(np.concatenate([x.ravel(), m.ravel()]), [1, 99])
    for j, (img, title) in enumerate(((x, "FFNO"), (m, "Multi3D"))):
        im = ax[i, j].imshow(img.T, origin="lower", cmap="gray", vmin=vmin, vmax=vmax, extent=ext, interpolation="none")
        ax[i, j].set_title(f"{chr(97 + 2 * i + j)}) {line}, {title}")
    ax[i, 0].set_ylabel("$y$ [Mm]")
    fig.colorbar(im, ax=ax[i], shrink=0.9, label="Line-core intensity")
for j in range(2):
    ax[1, j].set_xlabel("$x$ [Mm]")
fig.savefig(OUT, dpi=300); print("wrote", OUT)
