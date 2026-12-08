# Population errors of the zaug H I model in nw072100 695 and sw072050 70 (the appendix on additional snapshots):
# delta = |n_FFNO - n_Multi3D| / n_Multi3D over all levels and the voxels both grids share. The FFNO populations come from
# the FFNOInversion forward runs (outputs/forward_atmosphere_z.h5, m^-3, all 1116 native heights; the network predicts on
# every second one and the others are interpolated in ln n), the reference from Viggo Hansteen's Multi3D runs (out_pop,
# cm^-3) on every second native height and column (nw072100: 360 x 360 x 868 of 720 x 720 x 1116) or every second column
# of the 1440 x 1440 grid (sw072050: 720 x 720 x 668; the FFNO run takes every third, so the shared columns are every
# sixth, 240 x 240). Every Multi3D height is one of the FFNO's; statistics are given over all of them and over those the
# network predicted directly. Writes additional_snapshots_pops.json next to the figures.
import json
from pathlib import Path

import h5py
import numpy as np
from helita.sim.multi3d import Multi3dOut

D = "/mn/stornext/d9/data/harshm/data/ffnoml/"
VIGGO = "/mn/stornext/d19/RoCS/viggoh/3d/"
OUT = Path(D) / "analysis/zaug_paper_figs/figs/additional_snapshots_pops.json"
# name: (FFNO run, Multi3D run, FFNO column stride, Multi3D column stride) onto the shared columns
RUNS = {
    "nw072100_695": ("runtime/forward_nw072100_695_cpu_20261205", "nw072100_alt/thick/h/695", 2, 1),
    "sw072050_70": ("runtime/forward_sw072050_70_stride3_20261204", "sw072050/thick/h/070", 2, 3),
}


def value(q):
    return np.asarray(getattr(q, "value", q))


def stats(delta):
    p10, p50, p90 = np.percentile(delta, [10, 50, 90])
    return {"median": float(p50), "p10": float(p10), "p90": float(p90), "count": int(delta.size)}


results = {}
for name, (run, m3d, fs, ms) in RUNS.items():
    m = Multi3dOut(directory=VIGGO + m3d)
    m.readall()
    z_m3d = value(m.geometry.z) / 100.0
    n_m3d = value(m.atom.n)                                # (x, y, z, level), cm^-3
    with h5py.File(D + run + "/outputs/forward_atmosphere_z.h5", "r") as f:
        z_ffno = f["z_m"][:]
        iz = np.array([int(np.argmin(np.abs(z_ffno - z))) for z in z_m3d])
        assert np.abs(z_ffno[iz] - z_m3d).max() < 1.0, "Multi3D height missing from the FFNO grid"
        # FFNO-predicted heights: z[1], z[3], ..., z[1115] and the bottom z[1116] (1-based), i.e. even 0-based indices
        predicted = (iz % 2 == 0) | (iz == z_ffno.size - 1)
        pops = f["populations/H"]                          # (x, y, z, level), m^-3
        nx = min(pops.shape[0] // fs + (pops.shape[0] % fs > 0), n_m3d.shape[0] // ms + (n_m3d.shape[0] % ms > 0))
        all_delta, pred_delta = [], []
        for i in range(nx):
            ffno = pops[i * fs, ::fs, :, :][:, iz, :] * 1e-6
            ref = n_m3d[i * ms, ::ms, :, :][: ffno.shape[0]]
            ffno = ffno[: ref.shape[0]]
            delta = np.abs(ffno - ref) / ref
            all_delta.append(delta.ravel().astype(np.float32))
            pred_delta.append(delta[:, predicted, :].ravel().astype(np.float32))
    results[name] = {
        "columns": [int(nx), int(ref.shape[0])],
        "heights": int(z_m3d.size),
        "predicted_heights": int(predicted.sum()),
        "all_heights": stats(np.concatenate(all_delta)),
        "predicted_heights_only": stats(np.concatenate(pred_delta)),
    }
    print(name, json.dumps(results[name]), flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(results, indent=1))
print("wrote", OUT)
