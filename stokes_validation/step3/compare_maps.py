# Phase 7 step 3: V and weak-field B∥ maps of Hα and Ca II 8542 on every 4th column (126 x 126): RH (the paper's),
# FFNOML with MULTI3D/RH populations ("m3d") and FFNOML with the zaug FFNO's populations ("ffno"). Prints the agreement,
# writes maps_summary.json and figures/step3_*.png.
#   B∥ = -Σ V dI/dλ / (C Σ (dI/dλ)²), C = 4.6686e-13 λ0² g_eff [G⁻¹ Å⁻¹] over the line core window.
import os, sys, json, h5py, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{HERE}/../figures", exist_ok=True)
runs = [r for r in sys.argv[1:]] or ["m3d", "ffno"]
ref = h5py.File(f"{HERE}/inputs_s4/rh_reference.h5", "r")
LINES = {"halpha": dict(lam0=6562.8, geff=1.048, half=0.35, offset=0), "ca8542": dict(lam0=8542.09, geff=1.10, half=0.25, offset=800)}

def wfa(stokes, w, lam0, geff, half):
    I, V = stokes[..., 0], stokes[..., 3]
    dI = np.gradient(I, w, axis=-1)
    sel = np.abs(w - lam0) <= half
    C = 4.6686e-13 * lam0 ** 2 * geff
    return -(V[..., sel] * dI[..., sel]).sum(-1) / (C * (dI[..., sel] ** 2).sum(-1))

def stats(a, b):
    a, b = a.ravel(), b.ravel()
    return dict(corr=float(np.corrcoef(a, b)[0, 1]), slope=float(a @ b / (b @ b)), rms_diff_over_rms=float(np.sqrt(np.mean((a - b) ** 2) / np.mean(b ** 2))))

syn = {}
for r in runs:
    a = h5py.File(f"{HERE}/outputs/{r}/synthesis.h5", "r")["intensity"][...][..., 0]
    syn[r] = a
summary = {}
for line, p in LINES.items():
    rh = ref[f"{line}/stokes"][...]; w = ref[f"{line}/wavelength_angstrom"][...]
    cubes = {"RH": rh} | {r: syn[r][:, :, p["offset"]:p["offset"] + 800, :] for r in runs}
    B = {k: wfa(c, w, p["lam0"], p["geff"], p["half"]) for k, c in cubes.items()}
    vl = np.argmax(np.abs(rh[..., 3]).reshape(-1, 800).mean(0))
    out = {"wfa_rms_rh_G": float(np.sqrt(np.mean(B["RH"] ** 2)))}
    for r in runs:
        out[f"B_wfa {r} vs RH"] = stats(B[r], B["RH"])
        out[f"V {r} vs RH (all λ)"] = stats(cubes[r][..., 3], rh[..., 3])
        core = np.argmin(np.median(rh[..., 0].reshape(-1, 800), 0))
        out[f"I core {r} vs RH"] = stats(cubes[r][..., core, 0], rh[..., core, 0])
    if "ffno" in runs and "m3d" in runs:
        out["B_wfa ffno vs m3d"] = stats(B["ffno"], B["m3d"])
        out["V ffno vs m3d (all λ)"] = stats(cubes["ffno"][..., 3], cubes["m3d"][..., 3])
    summary[line] = out
    names = ["RH"] + runs
    fig, ax = plt.subplots(3, len(names), figsize=(5 * len(names), 14))
    lim = np.percentile(np.abs(B["RH"]), 99)
    vlim = np.percentile(np.abs(rh[..., vl, 3]), 99.5)
    core = np.argmin(np.median(rh[..., 0].reshape(-1, 800), 0))
    for i, n in enumerate(names):   # maps displayed as img[:, ::-1].T, the user's convention
        ax[0, i].imshow(cubes[n][..., core, 0][:, ::-1].T, cmap="gray", origin="upper"); ax[0, i].set_title(f"{n}: I at {w[core]:.2f} Å")
        ax[1, i].imshow(cubes[n][..., vl, 3][:, ::-1].T, cmap="RdBu_r", vmin=-vlim, vmax=vlim, origin="upper"); ax[1, i].set_title(f"{n}: V at {w[vl]:.2f} Å")
        im = ax[2, i].imshow(B[n][:, ::-1].T, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="upper"); ax[2, i].set_title(f"{n}: WFA B∥ [G], core ±{p['half']} Å")
    fig.colorbar(im, ax=ax[2, :].tolist(), shrink=0.6)
    fig.suptitle(f"{line}: en024048, every 4th column (126 x 126)")
    fig.savefig(f"{HERE}/../figures/step3_{line}_maps.png", dpi=80); plt.close(fig)
    fig, ax = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.6))
    for i, r in enumerate(runs):
        a = np.atleast_1d(ax)[i]; a.plot(B["RH"].ravel(), B[r].ravel(), ",", alpha=0.4)
        a.plot([-lim, lim], [-lim, lim], "k-", lw=0.8); a.set_xlim(-2 * lim, 2 * lim); a.set_ylim(-2 * lim, 2 * lim)
        a.set_xlabel("RH WFA B∥ [G]"); a.set_ylabel(f"{r} WFA B∥ [G]"); a.set_title(f"{line} corr {out[f'B_wfa {r} vs RH']['corr']:.3f}")
    fig.tight_layout(); fig.savefig(f"{HERE}/../figures/step3_{line}_wfa_scatter.png", dpi=80); plt.close(fig)
print(json.dumps(summary, indent=1))
json.dump(summary, open(f"{HERE}/maps_summary.json", "w"), indent=1)
