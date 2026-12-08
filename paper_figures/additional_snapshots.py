"""Appendix on additional snapshots: line-core maps and NMAE of nw072100 695 and sw072050 70 for the zaug models.

H-alpha: Forward.jl on the 101-point grid of the main text, from the FFNO populations (ML mode) and from Viggo Hansteen's
converged Multi3D H I populations (bifrost mode) at the same columns and heights (additional_snapshots_forward.sh); the
line core is wavelength index 50 and I_wing the mean Multi3D intensity at index 100 (+818 km/s), as in Table 2.
Ca II 8542: no Multi3D Ca II populations exist for these snapshots, so the reference is the RH 1.5D synthesis of the same
snapshots (output_ray_<snap>.hdf5, air wavelengths, W Hz^-1 m^-2 sr^-1) and the FFNO side the FFNOInversion synthesis
of the forward runs (outputs/synthesis_dense_wide.h5, cgs I_nu divided by the region normalization); the line core is
at 854.209 nm (air, the main text's 854.4405 nm in vacuum) and I_wing the mean RH intensity at its reddest wavelength
(855.957 nm, +614 km/s). Each map pair is shown in units of its I_wing, with one range per pair (1st to 99th percentile
of both maps). The population errors come from additional_snapshots_pops.py.
usage: python additional_snapshots.py (FFNOML_RUN_DIR as for mpp.py, for the output directory)"""
import json
from pathlib import Path

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import mpp

D = "/mn/stornext/d9/data/harshm/data/ffnoml/"
A = D + "analysis/additional_snapshots/"
VIGGO = "/mn/stornext/d19/RoCS/viggoh/3d/"
CA_CORE_AIR = 854.209
SNAPSHOTS = [
    # FFNO forward run; Forward.jl ML and reference names, and the reference column stride onto the ML columns; RH file
    # and its column stride onto the FFNOInversion columns
    dict(label="nw072100 695", run="runtime/forward_nw072100_695_cpu_20261205", ml="nw072100_695m3d",
         ref="nw072100_695m3d", ref_stride=1, rh=VIGGO + "nw072100_alt/thick/ca/output_ray_695.hdf5", rh_stride=1),
    dict(label="sw072050 70", run="runtime/forward_sw072050_70_stride3_20261204", ml="sw072050_70m3dsub3",
         ref="sw072050_70m3d", ref_stride=3, rh=VIGGO + "sw072050/thick/ca/output_ray_070.hdf5", rh_stride=3),
]


def nmae(pred, ref, wing):
    return float(100.0 * np.mean(np.abs(pred - ref)) / wing)


def pixel_r(pred, ref):
    return float(np.corrcoef(pred.ravel(), ref.ravel())[0, 1])


def halpha(s):
    with h5py.File(A + f"training_FFNO3D_zscale_expand_lognlte/intensity_ml_{s['ml']}_FFNO3D_H.h5", "r") as f:
        pred = np.asarray(f["H/intensity"][:, :, 50], float)
    with h5py.File(A + f"IO/intensity_bifrost_{s['ref']}_H.h5", "r") as f:
        k = s["ref_stride"]
        ref = np.asarray(f["H/intensity"][::k, ::k, 50], float)[: pred.shape[0], : pred.shape[1]]
        wing = float(np.mean(f["H/intensity"][::k, ::k, 100][: pred.shape[0], : pred.shape[1]]))
    return pred, ref, wing


def calcium(s):
    with h5py.File(D + s["run"] + "/outputs/synthesis_dense_wide.h5", "r") as f:
        w = f["wavelength_m"][:] * 1e9
        sel = np.where(np.abs(w - CA_CORE_AIR) < 0.05)[0]
        norm = f["normalization"][sel[0]]
        cube = np.asarray(f["intensity"][:, :, sel[0]:sel[-1] + 1, 0, 0], float) * norm      # cgs I_nu
        j = np.searchsorted(w[sel], CA_CORE_AIR) - 1
        a = (CA_CORE_AIR - w[sel][j]) / (w[sel][j + 1] - w[sel][j])
        pred = (1 - a) * cube[:, :, j] + a * cube[:, :, j + 1]
    with h5py.File(s["rh"], "r") as f:
        wr = f["wavelength"][:]
        j = np.searchsorted(wr, CA_CORE_AIR) - 1
        a = (CA_CORE_AIR - wr[j]) / (wr[j + 1] - wr[j])
        k = s["rh_stride"]
        lo, hi = (np.asarray(f["intensity"][::k, ::k, i], float) * 1e3 for i in (j, j + 1))   # SI -> cgs
        ref = ((1 - a) * lo + a * hi)[: pred.shape[0], : pred.shape[1]]
        red = int(np.argmax(np.where(np.abs(wr - CA_CORE_AIR) < 2.0, wr, -np.inf)))            # reddest point of the line
        wing = float(np.mean(f["intensity"][::k, ::k, red][: pred.shape[0], : pred.shape[1]]) * 1e3)
        wing_v = 299792.458 * (wr[red] / CA_CORE_AIR - 1)
    return pred, ref, wing, wing_v


def grid_mm(run, stride, shape):
    with h5py.File(D + run + "/outputs/forward_atmosphere_z.h5", "r") as f:
        dx = (f["x_m"][1] - f["x_m"][0]) * 1e-6
    return dx * stride, (0.0, shape[0] * dx * stride, 0.0, shape[1] * dx * stride)


results, maps = {}, []
pops = json.loads((Path(mpp.RUN_DIR) / "figs" / "additional_snapshots_pops.json").read_text())
for s in SNAPSHOTS:
    hp, hr, hw = halpha(s)
    cp, cr, cw, cv = calcium(s)
    key = s["label"].replace(" ", "_")
    results[s["label"]] = {
        "population_delta": pops[key]["all_heights"],
        "halpha": {"nmae_pct": nmae(hp, hr, hw), "mean_diff_pct": float(100 * (hp.mean() - hr.mean()) / hw),
                   "r": pixel_r(hp, hr), "pixels": list(hp.shape)},
        "ca8542": {"nmae_pct": nmae(cp, cr, cw), "mean_diff_pct": float(100 * (cp.mean() - cr.mean()) / cw),
                   "r": pixel_r(cp, cr), "pixels": list(cp.shape), "wing_v_kms": float(cv)},
    }
    print(s["label"], json.dumps(results[s["label"]]), flush=True)
    # Forward.jl maps are on the reference columns (every 2nd native column for nw072100, every 6th for sw072050);
    # the FFNOInversion Ca II maps on the FFNO run's columns (every native column, every 3rd)
    maps.append(((hp / hw, hr / hw, grid_mm(s["run"], 2, hp.shape)[1]), (cp / cw, cr / cw, grid_mm(s["run"], 1, cp.shape)[1])))

out = Path(mpp.RUN_DIR) / "figs"
(out / "additional_snapshots.json").write_text(json.dumps(results, indent=1))

matplotlib.rc("font", size=8)
fig, axs, cbar_axs = mpp._paired_map_axes()
references = ("Multi3D", "RH")
for group, (label, pair_rows) in enumerate(zip([s["label"] for s in SNAPSHOTS], maps)):
    for row, (pred, ref, extent) in enumerate(pair_rows):
        vmin, vmax = mpp._pair_intensity_range(pred, ref)
        for col, (img, title) in enumerate(((pred, "FFNO"), (ref, references[row]))):
            ax = axs[row, 2 * group + col]
            image = ax.imshow(img.T, origin="lower", extent=extent, cmap="gray", vmin=vmin, vmax=vmax, aspect="equal")
            ax.set_xticks(mpp._interior_ticks(extent[1]))
            ax.set_yticks(mpp._interior_ticks(extent[3]))
            ax.text(0.03, 0.03, title, transform=ax.transAxes, ha="left", va="bottom", color="white")
            if row == 0:
                if col == 0:
                    ax.text(1.0, 1.03, label, transform=ax.transAxes, ha="center", va="bottom")
                ax.tick_params(axis="x", bottom=False, labelbottom=False)
            else:
                ax.set_xlabel("x [Mm]")
            if col == 0:
                ax.set_ylabel("y [Mm]")
                ax.text(0.03, 0.97, f"{chr(ord('a') + 2 * row + group)})", transform=ax.transAxes, ha="left", va="top",
                        color="white", fontweight="bold")
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)
        fig.colorbar(image, cax=cbar_axs[row, group],
                     label=r"$I/I_{\rm wing}$, H$\alpha$" if row == 0 else r"$I/I_{\rm wing}$, Ca II 8542")
fig.savefig(out / "additional_snapshots_line_core.pdf", dpi=300, format="pdf", pad_inches=0.1)
print("wrote", out / "additional_snapshots_line_core.pdf")
