# Population errors of the zaug H I model in nw072100 695 and sw072050 70 (the appendix on additional snapshots):
# delta = |n_FFNO - n_Multi3D| / n_Multi3D over all levels and voxels. The FFNO populations come from the FFNOInversion
# forward runs on the grids of Viggo Hansteen's Multi3D H I runs (outputs/forward_atmosphere_z.h5, m^-3, population mesh
# off, so predicted at every height): every second column and 868 of the 1116 native heights of nw072100 (360 x 360 x
# 868), and every second column of the 1440 x 1440 grid and 668 heights of sw072050 (720 x 720 x 668). The reference is
# out_pop of those runs (cm^-3). Updates additional_snapshots_pops.json next to the figures.
# usage: python additional_snapshots_pops.py [name ...] (default: both)
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from helita.sim.multi3d import Multi3dOut

D = "/mn/stornext/d9/data/harshm/data/ffnoml/"
VIGGO = "/mn/stornext/d19/RoCS/viggoh/3d/"
OUT = Path(D) / "analysis/zaug_paper_figs/figs/additional_snapshots_pops.json"
# name: (FFNO run, Multi3D run)
RUNS = {
    "nw072100_695": ("runtime/forward_nw072100_695m3d_cpu_20261208", "nw072100_alt/thick/h/695"),
    "sw072050_70": ("runtime/forward_sw072050_70m3d_cpu_20261208", "sw072050/thick/h/070"),
}


def value(q):
    return np.asarray(getattr(q, "value", q))


def stats(delta):
    p10, p50, p90 = np.percentile(delta, [10, 50, 90])
    return {"median": float(p50), "p10": float(p10), "p90": float(p90), "count": int(delta.size)}


results = json.loads(OUT.read_text()) if OUT.exists() else {}
for name, (run, m3d) in RUNS.items():
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    m = Multi3dOut(directory=VIGGO + m3d)
    m.readall()
    z_m3d = value(m.geometry.z) / 100.0
    n_m3d = value(m.atom.n)                                # (x, y, z, level), cm^-3
    with h5py.File(D + run + "/outputs/forward_atmosphere_z.h5", "r") as f:
        z_ffno = f["z_m"][:]
        iz = np.array([int(np.argmin(np.abs(z_ffno - z))) for z in z_m3d])
        assert np.abs(z_ffno[iz] - z_m3d).max() < 1.0, "Multi3D height missing from the FFNO grid"
        pops = f["populations/H"]                          # (x, y, z, level), m^-3
        assert pops.shape[:2] == n_m3d.shape[:2], (pops.shape, n_m3d.shape)
        deltas = []
        for i in range(pops.shape[0]):
            ffno = pops[i][:, iz, :] * 1e-6
            ref = n_m3d[i]
            deltas.append((np.abs(ffno - ref) / ref).ravel().astype(np.float32))
    results[name] = {"columns": list(pops.shape[:2]), "heights": int(z_m3d.size), "delta": stats(np.concatenate(deltas))}
    print(name, json.dumps(results[name]), flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(results, indent=1))
print("wrote", OUT)
