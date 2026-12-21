# FFNOML vs RH Stokes on the subset columns: numbers (printed, and summary.json) and figures in figures/.
#   python compare_rh.py [synthesis.h5] [tag]
import sys, json, os, h5py, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
syn_path = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/outputs/synthesis.h5"
tag = sys.argv[2] if len(sys.argv) > 2 else "rh_atoms"
os.makedirs(f"{HERE}/figures", exist_ok=True)

with h5py.File(syn_path, "r") as f:
    syn = f["intensity"][...]                      # NumPy (x, y, λ, S[, time]) of Julia (time, S, λ, y, x)
    wave = f["wavelength_m"][...] * 1e10
if syn.ndim == 5:
    syn = syn[..., 0]
ref = h5py.File(f"{HERE}/inputs/rh_reference.h5", "r")
LINES = [("halpha", 0.0), ("ca8542", 0.0), ("fe6173", 0.0)]
NAMES = "IQUV"
summary = {}
start = 0
for line, _ in LINES:
    r = ref[f"{line}/stokes"][...]                 # (x, y, λ, S), SI
    rw = ref[f"{line}/wavelength_angstrom"][...]
    nl = len(rw)
    s = syn[:, :, start:start + nl, :]; sw = wave[start:start + nl]; start += nl
    assert np.allclose(sw, rw, atol=2e-3), (line, sw[:3], rw[:3])
    out = {}
    I_r, I_s = r[..., 0], s[..., 0]
    cont = (I_s[..., :5].mean(-1) / I_r[..., :5].mean(-1))
    out["continuum_ratio_median"] = float(np.median(cont))
    out["continuum_ratio_p5_p95"] = [float(np.percentile(cont, 5)), float(np.percentile(cont, 95))]
    rel = (I_s - I_r) / I_r
    out["I_rel_diff_rms"] = float(np.sqrt(np.mean(rel ** 2)))
    out["I_rel_diff_median_abs"] = float(np.median(np.abs(rel)))
    core = np.argmin(np.median(I_r.reshape(-1, nl), 0))
    out["core_wavelength_rh"] = float(rw[core])
    out["core_wavelength_ffnoml"] = float(sw[np.argmin(np.median(I_s.reshape(-1, nl), 0))])
    out["I_core_ratio_median"] = float(np.median(I_s[..., core] / I_r[..., core]))
    out["I_core_corr"] = float(np.corrcoef(I_s[..., core].ravel(), I_r[..., core].ravel())[0, 1])
    for k in (1, 2, 3):
        a, b = s[..., k].ravel(), r[..., k].ravel()
        scale = np.sqrt(np.mean(b ** 2))
        slope = float(np.dot(a, b) / np.dot(b, b))
        out[f"{NAMES[k]}_slope_vs_rh"] = slope
        out[f"{NAMES[k]}_corr"] = float(np.corrcoef(a, b)[0, 1])
        out[f"{NAMES[k]}_rms_diff_over_rms_rh"] = float(np.sqrt(np.mean((a - b) ** 2)) / scale)
        out[f"{NAMES[k]}_rms_rh_over_Ic"] = float(scale / np.median(I_r[..., :5]))
        amax_s, amax_r = np.abs(s[..., k]).max(-1), np.abs(r[..., k]).max(-1)
        strong = amax_r > np.percentile(amax_r, 50)
        out[f"{NAMES[k]}_peak_ratio_median_strong_half"] = float(np.median(amax_s[strong] / amax_r[strong]))
    summary[line] = out

    # figures: core I and V maps (RH, FFNOML), scatter of V, mean profiles and the pixel with the strongest V
    vmax_idx = np.unravel_index(np.argmax(np.abs(r[..., 3]).max(-1)), r.shape[:2])
    vl = np.argmax(np.abs(r[..., 3]).reshape(-1, nl).mean(0))
    fig, ax = plt.subplots(3, 4, figsize=(17, 12))
    for col, (name, cube) in enumerate([("RH", r), ("FFNOML", s)]):
        ax[0, col].imshow(cube[..., core, 0].T, origin="lower", cmap="gray"); ax[0, col].set_title(f"{name} I at {rw[core]:.2f} Å")
        lim = np.abs(r[..., vl, 3]).max()
        ax[0, col + 2].imshow(cube[..., vl, 3].T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[0, col + 2].set_title(f"{name} V at {rw[vl]:.2f} Å")
    for k in range(4):
        a = ax[1, k]
        a.plot(rw, r[..., k].reshape(-1, nl).mean(0) if k == 0 else np.abs(r[..., k]).reshape(-1, nl).mean(0), "k", label="RH")
        a.plot(sw, s[..., k].reshape(-1, nl).mean(0) if k == 0 else np.abs(s[..., k]).reshape(-1, nl).mean(0), "r--", label="FFNOML")
        a.set_title(("mean " if k == 0 else "mean |") + NAMES[k] + ("" if k == 0 else "|")); a.legend()
        b = ax[2, k]
        b.plot(rw, r[vmax_idx][:, k], "k", label="RH"); b.plot(sw, s[vmax_idx][:, k], "r--", label="FFNOML")
        b.set_title(f"{NAMES[k]}, column {tuple(int(v) for v in vmax_idx)} (strongest V)"); b.legend()
    fig.suptitle(f"{line}: FFNOML ({tag}) vs RH 1.5D, en024048, 32 x 32 columns")
    fig.tight_layout(); fig.savefig(f"{HERE}/figures/{line}_{tag}.png", dpi=90); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    for k in range(4):
        a, b = s[..., k].ravel(), r[..., k].ravel()
        sel = np.random.default_rng(0).choice(a.size, min(a.size, 200000), replace=False)
        ax[k].plot(b[sel], a[sel], ",", alpha=0.3)
        lo, hi = np.percentile(b, [0.01, 99.99]); ax[k].plot([lo, hi], [lo, hi], "k-", lw=0.8)
        ax[k].set_xlabel("RH"); ax[k].set_ylabel("FFNOML"); ax[k].set_title(f"{line} {NAMES[k]}")
    fig.tight_layout(); fig.savefig(f"{HERE}/figures/{line}_{tag}_scatter.png", dpi=90); plt.close(fig)

print(json.dumps(summary, indent=1))
json.dump(summary, open(f"{HERE}/summary_{tag}.json", "w"), indent=1)
