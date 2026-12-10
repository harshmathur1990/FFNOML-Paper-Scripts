"""SunnyNet-style population and spectrum diagnostics for the paper.

Computes the normalised population difference |n_pred - n_true| / n_true used
by Chappell & Pereira (2022), its median and 10th/90th percentiles over all
points and levels, per-level histograms, and the horizontal median as a
function of average column mass. Also plots spatially averaged spectra with
the relative difference Delta I / I0.

Multi3D populations are read directly from ``out_pop``, which stores the NLTE
populations, the LTE populations and the total population as consecutive
Fortran-ordered float32 blocks of shape [nx, ny, nz, nlevel] in cm^-3.
"""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ffno.config import MODEL, MODEL_DIR, PRED_DIR


TEST_DATASETS = [
    ("en024048_hion", "385", "In-family"),
    ("nw012023", "1050", "In-family"),
    ("ch024031_by200bz005", "450", "Out-of-family"),
    ("cbh24", "s0957", "In-family"),  # zaug, H I and Ca II: cbh24 s0910 is in their training sets
]

ATOM_LABELS = {
    "H": [f"H {level}" for level in range(1, 7)],
    "CA": [f"CA {level}" for level in range(1, 7)],
}

LINE_NAMES = {"H": r"H$\alpha$", "CA": r"Ca II 8542 $\mathrm{\AA}$"}

# Velocity window for the mean spectra; SunnyNet shows +-127 km/s for H-alpha.
LINE_VELOCITY_LIMIT = {"H": 130.0, "CA": 100.0}

# Published SunnyNet values (Chappell & Pereira 2022, Sects. 3.3-3.5).
SUNNYNET_REFERENCE = [
    ("Enhanced network, t = 4890 s", "In-family", 0.204, 0.036, 0.634),
    ("Flaring, t = 9570 s", "In-family", 0.286, 0.049, 1.015),
    ("Extended", "Out-of-family", 0.699, 0.132, 11.583),
    ("High resolution", "Out-of-family", 0.726, 0.110, 4.404),
]

HIST_EDGES = np.logspace(-4, 2, 121)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--atoms", nargs="+", default=["H", "CA"])
    parser.add_argument("--output-dir", default="paper_plots")
    return parser.parse_args()


def fnoml_dir():
    return Path(PRED_DIR) / "FFNOML"


def prediction_path(name, atom):
    return fnoml_dir() / MODEL_DIR / f"output_3D_sim_s5_{name}_{MODEL}_{atom}.hdf5"


def prediction_input_path(name):
    return fnoml_dir() / MODEL_DIR / f"3D_sim_predict_{name}.hdf5"


def multi3d_nlte_populations(sim, snap, atom, shape):
    """Memory-map the Multi3D NLTE populations [nx, ny, nz, nlevel] in m^-3 / 1e6."""
    path = Path(PRED_DIR) / "bifrost_data" / sim / snap / atom / "out_pop"
    expected = (2 * shape[3] + 1) * int(np.prod(shape)) // shape[3] * 4
    if path.stat().st_size != expected:
        raise ValueError(f"Unexpected size for {path}: {path.stat().st_size} != {expected}")
    return np.memmap(path, dtype="float32", mode="r", shape=shape, order="F", offset=0)


def average_column_mass(name):
    """Horizontally averaged column mass [kg m^-2] for each depth index."""
    with h5py.File(prediction_input_path(name), "r") as f:
        log_rho = f["inputs"][0, 5]
        z = f["z_scale"][0, :, 0, 0].astype(np.float64) * 1e6

    rho = 10.0 ** log_rho.astype(np.float64)
    dz = np.abs(np.diff(z))[:, None, None]
    layer = 0.5 * (rho[1:] + rho[:-1]) * dz
    column_mass = np.concatenate([np.zeros((1,) + rho.shape[1:]), np.cumsum(layer, axis=0)])
    # The top cell has no overlying layer in the grid; give it half its own layer.
    column_mass[0] = 0.5 * layer[0]
    return column_mass.mean(axis=(1, 2)), z * 1e-6


def population_diagnostics(sim, snap, atom):
    name = f"{sim}_{snap}"
    with h5py.File(prediction_path(name, atom), "r") as f:
        pred = f["nlte_populations"]
        shape = pred.shape
        true = multi3d_nlte_populations(sim, snap, atom, shape)
        nlevel = shape[3]
        nz = shape[2]

        hist = np.zeros((nlevel, HIST_EDGES.size - 1), dtype=np.int64)
        median_by_depth = np.full((nlevel, nz), np.nan)
        samples = []
        level_stats = []

        for level in range(nlevel):
            pred_level = pred[:, :, :, level].astype(np.float64)
            true_level = np.asarray(true[:, :, :, level], dtype=np.float64) * 1e6
            valid = np.isfinite(pred_level) & np.isfinite(true_level) & (true_level > 0)
            rel = np.full(pred_level.shape, np.nan)
            rel[valid] = np.abs(pred_level[valid] - true_level[valid]) / true_level[valid]

            values = rel[valid]
            hist[level] = np.histogram(np.clip(values, HIST_EDGES[0], HIST_EDGES[-1]), HIST_EDGES)[0]
            median_by_depth[level] = np.nanmedian(rel.reshape(-1, nz), axis=0)
            level_stats.append(
                {
                    "median": float(np.median(values)),
                    "p10": float(np.percentile(values, 10)),
                    "p90": float(np.percentile(values, 90)),
                }
            )
            samples.append(values)

    values = np.concatenate(samples)
    aggregate = {
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
        "n": int(values.size),
    }
    column_mass, z = average_column_mass(name)
    return {
        "aggregate": aggregate,
        "per_level": level_stats,
        "hist": hist,
        "median_by_depth": median_by_depth,
        "column_mass": column_mass,
        "z": z,
    }


def read_intensity(path, atom):
    with h5py.File(path, "r") as f:
        intensity = np.asarray(f[atom]["intensity"], dtype=np.float64)
        wave = np.asarray(f[atom]["wave"], dtype=np.float64).squeeze()
    matching = [axis for axis, size in enumerate(intensity.shape) if size == wave.size]
    return np.moveaxis(intensity, matching[-1], -1), wave


def mean_spectra(sim, snap, atom):
    name = f"{sim}_{snap}"
    ml, wave = read_intensity(fnoml_dir() / MODEL_DIR / f"intensity_ml_{name}_{MODEL}_{atom}.h5", atom)
    ref, ref_wave = read_intensity(Path(PRED_DIR) / "ffnoml" / "reference" / "multi3d_synthesis" / f"intensity_bifrost_{name}_{atom}.h5", atom)
    if ml.shape != ref.shape or not np.allclose(wave, ref_wave):
        raise ValueError(f"Intensity grid mismatch for {name} {atom}")
    valid = np.all(np.isfinite(ml), axis=-1) & np.all(np.isfinite(ref), axis=-1)
    return wave, ml[valid].mean(axis=0), ref[valid].mean(axis=0)


def velocity_axis(wave):
    centre = wave[wave.size // 2]
    return 299792.458 * (wave - centre) / centre


def plot_population_figure(results, atom, output_dir):
    ncols = len(TEST_DATASETS)
    fig, axes = plt.subplots(2, ncols, figsize=(3.2 * ncols, 5.6), sharey="row", squeeze=False)
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, len(ATOM_LABELS[atom])))
    centres = np.sqrt(HIST_EDGES[1:] * HIST_EDGES[:-1])

    for col, (sim, snap, role) in enumerate(TEST_DATASETS):
        res = results[(sim, snap)]
        top, bottom = axes[0, col], axes[1, col]
        for level, label in enumerate(ATOM_LABELS[atom]):
            fraction = res["hist"][level] / res["hist"][level].sum()
            top.step(centres, fraction, where="mid", color=colors[level], lw=1.0, label=label)
            bottom.plot(res["column_mass"], res["median_by_depth"][level], color=colors[level], lw=1.0)
        top.set_xscale("log")
        top.set_xlim(1e-4, 1e2)
        top.set_title(f"{sim} {snap}\n({role})", fontsize=9)
        top.set_xlabel(r"$|n_{\rm pred}-n_{\rm true}|/n_{\rm true}$")
        bottom.set_xscale("log")
        bottom.set_yscale("log")
        bottom.set_xlim(1e-6, 1e2)
        bottom.set_xlabel(r"Average column mass [kg m$^{-2}$]")
        stats = res["aggregate"]
        top.text(
            0.03, 0.95,
            f"median {stats['median']:.3f}\nP10 {stats['p10']:.3f}\nP90 {stats['p90']:.3f}",
            transform=top.transAxes, va="top", fontsize=7,
        )
    axes[0, 0].set_ylabel("Fraction of points")
    axes[1, 0].set_ylabel(r"Median $|n_{\rm pred}-n_{\rm true}|/n_{\rm true}$")
    axes[0, -1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    path = Path(output_dir) / f"sunnynet_population_metrics_{atom}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_mean_spectra_figure(atoms, output_dir):
    ncols = len(TEST_DATASETS)
    fig, axes = plt.subplots(
        2 * len(atoms), ncols, figsize=(3.2 * ncols, 3.4 * len(atoms)),
        sharex="row", squeeze=False, gridspec_kw={"height_ratios": [2, 1] * len(atoms)},
    )
    for row, atom in enumerate(atoms):
        for col, (sim, snap, role) in enumerate(TEST_DATASETS):
            wave, ml, ref = mean_spectra(sim, snap, atom)
            v = velocity_axis(wave)
            top, bottom = axes[2 * row, col], axes[2 * row + 1, col]
            top.plot(v, ref, color="k", lw=1.0, label="Multi3D")
            top.plot(v, ml, color="tab:red", lw=1.0, ls="--", label="FFNO")
            bottom.plot(v, 100 * (ml - ref) / ref, color="tab:red", lw=1.0)
            bottom.axhline(0.0, color="k", lw=0.5)
            limit = LINE_VELOCITY_LIMIT[atom]
            window = np.abs(v) <= limit
            for ax in (top, bottom):
                ax.set_xlim(-limit, limit)
            top.set_ylim(0.95 * min(ml[window].min(), ref[window].min()), 1.02 * max(ml[window].max(), ref[window].max()))
            delta = 100 * (ml - ref) / ref
            pad = 0.1 * np.ptp(delta[window]) + 0.1
            bottom.set_ylim(delta[window].min() - pad, delta[window].max() + pad)
            if row == 0:
                top.set_title(f"{sim} {snap}\n({role})", fontsize=9)
            bottom.set_xlabel(r"$\Delta v$ [km s$^{-1}$]")
            if col == 0:
                top.set_ylabel(f"{LINE_NAMES[atom]}\n" + r"$\langle I\rangle$")
                bottom.set_ylabel(r"$\Delta I/I_0$ [%]")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = Path(output_dir) / f"mean_spectra_{'_'.join(atoms)}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {"sunnynet_reference": SUNNYNET_REFERENCE, "ffno": {}}
    for atom in args.atoms:
        results = {}
        for sim, snap, role in TEST_DATASETS:
            print(f"Computing {atom} diagnostics for {sim} {snap}")
            res = population_diagnostics(sim, snap, atom)
            results[(sim, snap)] = res
            summary["ffno"][f"{atom}:{sim}_{snap}"] = {
                "role": role,
                "aggregate": res["aggregate"],
                "per_level": dict(zip(ATOM_LABELS[atom], res["per_level"])),
            }
        plot_population_figure(results, atom, output_dir)

    plot_mean_spectra_figure(args.atoms, output_dir)

    path = output_dir / "sunnynet_metrics.json"
    path.write_text(json.dumps(summary, indent=2))
    print(f"Saved {path}")

    print(f"\n{'Atom':<4} {'Atmosphere':<28} {'Role':<14} {'Median':>8} {'P10':>8} {'P90':>8}")
    for key, value in summary["ffno"].items():
        atom, name = key.split(":")
        a = value["aggregate"]
        print(f"{atom:<4} {name:<28} {value['role']:<14} {a['median']:8.3f} {a['p10']:8.3f} {a['p90']:8.3f}")
    print("\nSunnyNet (Chappell & Pereira 2022):")
    for label, role, median, p10, p90 in SUNNYNET_REFERENCE:
        print(f"{'H':<4} {label:<28} {role:<14} {median:8.3f} {p10:8.3f} {p90:8.3f}")


if __name__ == "__main__":
    main()
