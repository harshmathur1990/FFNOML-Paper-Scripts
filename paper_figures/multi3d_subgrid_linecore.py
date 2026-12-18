# Paper appendix (app:additional, fig:additional): line-core maps of H-alpha (top) and Ca II 8542 (bottom) synthesized from the
# FFNO and Multi3D populations of nw072100 695 (240 x 240 columns at 300 km) and sw072050 70 (288 x 288 columns at 250 km) on the
# grids of the Betzy Multi3D runs (the original Multi3D, the model atoms and settings of the training references for H I and of
# the nw072100 481 Ca II solution for Ca II).
# nw072100 695: H I 400 iterations, then a restart for 500 more, not converged (max relative change 2.6e-3, flat); Ca II converged
# at iteration 225. The numbers of the text: multi3d_subgrid_nw072100_695.py.
# sw072050 70: H I 300 iterations (the first run diverged at iteration 332), then a restart from iteration 300 (useoldn = 1) for
# 500 more, not converged (max relative change 0.12 and rising, in a few cells); Ca II converged at iteration 214.
# Multi3D populations: output/out_pop, copied to bifrost_data/<sim>/<snap>sub<k>/{H,CA}/out_pop; FFNO populations: FFNOInversion
# forward runs on the same grids (runtime/forward_<name>_cpu_20261209). Spectra: Forward.jl with analysis/multi3d_subgrid/forward.sh
# (ATOM=CA for Ca II), line core at index 50 of the 101-point grid, I_wing the mean Multi3D intensity at index 100.
import h5py, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
G = "/mn/stornext/d9/data/harshm/data/ffnoml/analysis/multi3d_subgrid/"
OUT = "/mn/stornext/d9/data/harshm/FNOML-Paper/images/multi3d_subgrid_linecore.pdf"
SNAPS = (("nw072100_695sub3", "nw072100 695", 0.3), ("sw072050_70sub5", "sw072050 70", 0.25))     # name, label, spacing [Mm]

maps = {}
for name, label, _ in SNAPS:
    for atom in ("H", "CA"):
        with h5py.File(G + f"training_FFNO3D_zscale_expand_lognlte/intensity_ml_{name}_FFNO3D_{atom}.h5") as h:
            X = h[f"{atom}/intensity"][...].astype(float)
        with h5py.File(G + f"IO/intensity_bifrost_{name}_{atom}.h5") as h:
            M = h[f"{atom}/intensity"][...].astype(float)
        x, m = X[..., 50], M[..., 50]
        iw = M[..., 100].mean()
        print(f"{label} {atom} line core: NMAE {100 * np.mean(np.abs(x - m)) / iw:.1f}% of I_wing, "
              f"mean difference {100 * (x.mean() - m.mean()) / iw:+.1f}%, "
              f"r {np.corrcoef((x / X[..., 100]).ravel(), (m / M[..., 100]).ravel())[0, 1]:.3f}")
        maps[name, atom] = x, m

matplotlib.rc("font", size=8)
S, L, B, T, R, CB, GAP = 1.9, 0.62, 0.42, 0.22, 0.5, 0.08, 0.62     # inches: panel; left, bottom, top, right margins; colorbar width; block gap
W, H = 2 * (L + 2 * S + 0.06 + CB) + GAP + R, B + 2 * S + T
fig = plt.figure(figsize=(W, H))
box = lambda x0, y0, w, h: fig.add_axes([x0 / W, y0 / H, w / W, h / H])
for i, (atom, line) in enumerate((("H", r"H$\alpha$"), ("CA", "Ca II 8542 Å"))):
    y0 = B + (1 - i) * S
    for k, (name, label, dx) in enumerate(SNAPS):
        x0 = L + k * (L + 2 * S + 0.06 + CB + GAP)
        x, m = maps[name, atom]
        ext = [0, x.shape[0] * dx, 0, x.shape[1] * dx]
        vmin, vmax = np.percentile(np.concatenate([x.ravel(), m.ravel()]), [1, 99])
        for j, (img, title) in enumerate(((x, "FFNO"), (m, "Multi3D"))):
            a = box(x0 + j * S, y0, S, S)
            im = a.imshow(img.T, origin="lower", cmap="gray", vmin=vmin, vmax=vmax, extent=ext, interpolation="none")
            a.set_xticks(range(0, 71, 20)); a.set_yticks(range(0, 71, 20))
            a.text(0.04, 0.96, f"{chr(97 + 4 * i + 2 * k + j)})", transform=a.transAxes, ha="left", va="top", color="w")
            if i == 0:
                a.set_title(f"{label}, {title}")
                a.tick_params(labelbottom=False)
            else:
                a.set_xlabel("$x$ [Mm]")
            if j == 0:
                a.set_ylabel(f"{line}\n$y$ [Mm]")
            else:
                a.tick_params(labelleft=False)
        fig.colorbar(im, cax=box(x0 + 2 * S + 0.06, y0 + 0.05 * S, CB, 0.9 * S), label="Line-core intensity")
fig.savefig(OUT, dpi=300); print("wrote", OUT)
