# Paper figure and numbers: H-alpha line core and red wing (+15.96 km/s) of nw072100 snapshot 481 at all 720 x 720 columns of the
# native 720 x 720 x 635 grid, synthesised with our formal solution from FFNO populations predicted on the native grid and from
# the native-grid Multi3D populations
# (Forward.jl, intensity_ml_* and intensity_bifrost_*). The line core is wavelength index 50 of the 101-point grid, as for
# Table 3 and Fig. 2; the wing is interpolated linearly in wavelength. Statistics are over all pixels, without clipping.
import h5py, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/mn/stornext/d9/data/harshm/data/ffnoml/"; C = 299792.458
OUT = D + "analysis/zaug_paper_compare/full/figs/extended_nw072100_481_halpha.pdf"
V_WING, DX = 15.96, 0.1                          # km/s, Mm

with h5py.File(D + "analysis/zaug_paper_compare/full/run/training_FFNO3D_zscale_expand_lognlte/intensity_ml_nw072100_s481full_FFNO3D_H.h5") as f:
    w = f["H/wave"][:]; X = f["H/intensity"][...].astype(float)
# Multi3D reference: Tiago's converged Multi3D H I populations on the full 720 x 720 x 635 grid, synthesised at all columns
# (bifrost_data/nw072100/s481full)
with h5py.File(D + "reference/multi3d_synthesis/level-fractions-capacity/intensity_bifrost_nw072100_s481full_H.h5") as f:
    assert np.allclose(f["H/wave"][:], w); M = f["H/intensity"][...].astype(float)

def at(I, lam):
    j = np.searchsorted(w, lam) - 1; a = (lam - w[j]) / (w[j + 1] - w[j]); return (1 - a) * I[..., j] + a * I[..., j + 1]

w0 = w[w.size // 2]
rows = [("core", X[..., 50], M[..., 50]), ("wing", at(X, w0 * (1 + V_WING / C)), at(M, w0 * (1 + V_WING / C)))]
for key, x, m in rows:
    q = x / m
    print(f"{key}: mean FFNO {x.mean():.2f} Multi3D {m.mean():.2f} ratio {x.mean() / m.mean():.3f}; "
          f"NMAE {100 * np.mean(np.abs(x - m)) / m.mean():.1f}%; r {np.corrcoef(x.ravel(), m.ravel())[0, 1]:.3f}; "
          f"pixel ratio P10/50/90 {np.percentile(q, 10):.2f}/{np.median(q):.2f}/{np.percentile(q, 90):.2f}; "
          f"ratio in darkest quartile of Multi3D {np.mean(q[m < np.percentile(m, 25)]):.2f}, brightest {np.mean(q[m > np.percentile(m, 75)]):.2f}")
mx, mm = X.mean((0, 1)), M.mean((0, 1)); v = C * (w - w0) / w0; s = np.abs(v) < 100
print(f"mean profile ratio within 100 km/s: {(mx / mm)[s].min():.3f} to {(mx / mm)[s].max():.3f}; at core {mx[50] / mm[50]:.3f}")

matplotlib.rc("font", size=8)
fig, ax = plt.subplots(2, 2, figsize=(5.4, 4.9), constrained_layout=True)
ext = [0, X.shape[0] * DX, 0, X.shape[1] * DX]
for i, (key, x, m) in enumerate(rows):
    name = "core" if key == "core" else "wing"
    for j, (img, title) in enumerate(((x, "FFNO"), (m, "Multi3D"))):
        im = ax[i, j].imshow(img.T, origin="lower", cmap="magma", vmin=0.0, vmax=18.0, extent=ext, interpolation="none")
        ax[i, j].set_title(f"{chr(97 + 2 * i + j)}) {title}, {name}")
fig.colorbar(im, ax=ax, shrink=0.9, label="Intensity")
for a in ax.flat: a.set_xlabel("$x$ [Mm]"); a.set_ylabel("$y$ [Mm]")
fig.savefig(OUT, dpi=300); print("wrote", OUT)
