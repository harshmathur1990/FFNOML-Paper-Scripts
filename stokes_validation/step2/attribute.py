# Phase 7 step 2: what each ingredient of the tiago2 fine-structure atom changes in Hα against the paper's RH atom (all
# on MULTI3D's populations), and each synthesis against RH. Prints a table, writes attribution.json and figures.
import os, json, h5py, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = h5py.File(f"{HERE}/inputs/rh_reference.h5", "r")
rh = ref["halpha/stokes"][...]; w = ref["halpha/wavelength_angstrom"][...]

def load(path):
    a = h5py.File(path, "r")["intensity"][...][..., 0]
    return a[:, :, :800, :]

runs = {"s0": load(f"{HERE}/outputs/synthesis.h5")}
for n in ["s1", "s2", "s3", "s4", "s5", "s6", "fs"]:
    runs[n] = load(f"{HERE}/outputs/step2/synthesis_{n}.h5")
labels = {"s0": "paper RH atom, line_center atom (step 1)", "s1": "paper atom, line_center reference",
          "s2": "+ tiago2 energies (NIST f.s. offsets)", "s3": "+ tiago2 f-values", "s4": "+ tiago2 natural damping",
          "s5": "+ tiago2 van der Waals (Unsöld H)", "s6": "+ tiago2 quadratic Stark (none)", "fs": "tiago2 fine-structure atom"}
wing = np.abs(w - 6562.8) > 1.0

def centre(I):      # line-minimum wavelength by a parabola through the three lowest points
    k = np.clip(np.argmin(I, -1), 1, I.shape[-1] - 2)
    y0, y1, y2 = [np.take_along_axis(I, (k + d)[..., None], -1)[..., 0] for d in (-1, 0, 1)]
    return w[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (w[1] - w[0])

def peaks(s, k):
    return np.abs(s[..., k]).max(-1)

strong = peaks(rh, 3) > np.median(peaks(rh, 3))

def metrics(a, b):  # a relative to b
    I_a, I_b = a[..., 0], b[..., 0]
    core = np.argmin(I_b, -1)[..., None]
    out = {"I_rms_rel": float(np.sqrt(np.mean(((I_a - I_b) / I_b) ** 2))),
           "I_wing_rel_median": float(np.median(((I_a - I_b) / I_b)[..., wing])),
           "I_core_ratio_median": float(np.median(np.take_along_axis(I_a, core, -1) / np.take_along_axis(I_b, core, -1))),
           "centre_shift_mA_median": float(np.median(centre(I_a) - centre(I_b)) * 1e3)}
    for k, n in ((1, "Q"), (2, "U"), (3, "V")):
        out[f"{n}_peak_ratio"] = float(np.median(peaks(a, k)[strong] / peaks(b, k)[strong]))
        out[f"{n}_rms_rel"] = float(np.sqrt(np.mean((a[..., k] - b[..., k]) ** 2)) / np.sqrt(np.mean(b[..., k] ** 2)))
    return out

order = ["s0", "s1", "s2", "s3", "s4", "s5", "s6", "fs"]
result = {"steps": {}, "vs_rh": {}}
for prev, cur in zip(order[:-2], order[1:-1]):
    result["steps"][f"{cur} vs {prev}"] = metrics(runs[cur], runs[prev])
result["s6 vs fs (must be ~0)"] = {"max_abs_rel_I": float(np.max(np.abs(runs["s6"][..., 0] / runs["fs"][..., 0] - 1))),
                                   "max_abs_V_over_maxV": float(np.max(np.abs(runs["s6"][..., 3] - runs["fs"][..., 3])) / np.max(np.abs(runs["fs"][..., 3])))}
result["fs vs s0 (total)"] = metrics(runs["fs"], runs["s0"])
for n in order:
    result["vs_rh"][n] = metrics(runs[n], rh)
json.dump(result, open(f"{HERE}/step2/attribution.json", "w"), indent=1)

cols = ["I_rms_rel", "I_wing_rel_median", "I_core_ratio_median", "centre_shift_mA_median", "V_peak_ratio", "Q_peak_ratio", "U_peak_ratio"]
print("%-50s" % "step (relative to the previous)" + "".join("%14s" % c[:13] for c in cols))
for k, v in list(result["steps"].items()) + [("fs vs s0 (total)", result["fs vs s0 (total)"])]:
    print("%-50s" % (k + ": " + labels.get(k.split()[0], ""))[:50] + "".join("%14.4f" % v[c] for c in cols))
print("s6 vs fs:", result["s6 vs fs (must be ~0)"])
print("\nagainst RH")
for n in order:
    v = result["vs_rh"][n]; print("%-50s" % (n + ": " + labels[n])[:50] + "".join("%14.4f" % v[c] for c in cols))

fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
for n, st in (("s0", "b-"), ("fs", "r--")):
    s = runs[n]
    ax[0, 0].plot(w, s[..., 0].reshape(-1, 800).mean(0), st, label=labels[n])
    for i, k in enumerate((3, 1)):
        ax[0, 1 + i].plot(w, np.abs(s[..., k]).reshape(-1, 800).mean(0), st, label=labels[n])
for i, k in enumerate((0, 3, 1)):
    f = (lambda a: a[..., 0]) if k == 0 else (lambda a, k=k: np.abs(a[..., k]))
    ax[0, i].plot(w, f(rh).reshape(-1, 800).mean(0), "k:", label="RH")
    ax[0, i].set_title(["mean I", "mean |V|", "mean |Q|"][i]); ax[0, i].legend(fontsize=7)
    ax[0, i].set_xlim(6560.5, 6565) if k else None
for prev, cur in zip(order[:-2], order[1:-1]):
    a, b = runs[cur], runs[prev]
    ax[1, 0].plot(w, ((a[..., 0] - b[..., 0]) / b[..., 0]).reshape(-1, 800).mean(0), label=labels[cur])
    ax[1, 1].plot(w, (np.abs(a[..., 3]) - np.abs(b[..., 3])).reshape(-1, 800).mean(0), label=labels[cur])
    ax[1, 2].plot(w, (np.abs(a[..., 1]) - np.abs(b[..., 1])).reshape(-1, 800).mean(0), label=labels[cur])
for i, t in enumerate(["mean ΔI/I per step", "mean Δ|V| per step", "mean Δ|Q| per step"]):
    ax[1, i].set_title(t); ax[1, i].legend(fontsize=7)
    if i: ax[1, i].set_xlim(6560.5, 6565)
fig.suptitle("Hα: paper's RH atom → tiago2 fine-structure atom, one ingredient at a time (MULTI3D populations, 32 x 32 columns)")
fig.tight_layout(); fig.savefig(f"{HERE}/figures/halpha_step2_attribution.png", dpi=90)
