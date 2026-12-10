"""Diagnostic for the appendix on additional snapshots: is the H-alpha error of the FFNO in nw072100 695 its own, or a
difference between Viggo Hansteen's Multi3D setup (atom.h6, solver 3, convlim 3e-3) and that of the training and test
references (atom.h6_tiago2, solver 2, convlim 1e-3)? Snapshot 480 of his runs is one dump before 481 of the paper
(Tiago Pereira's Multi3D, the setup of the training data), so the FFNO is evaluated against his 480 as against 481.

This writes bifrost_data/nw072100/480m3d: the atmosphere his Multi3D run used (out_atm: n_e, T, v in km/s, rho, the
atm3d layout of the FFNO inputs) on its grid (out_par: 360 x 360 x 868, cm), with H/out_pop linking his populations.
usage: python make_nw072100_480_inputs.py"""
import os

import numpy as np
from helita.sim.multi3d import Multi3dOut

RUN = "/mn/stornext/d19/RoCS/viggoh/3d/nw072100_alt/thick/h/480"
O = "/mn/stornext/d9/data/harshm/data/bifrost_data/nw072100/480m3d/"


def value(q):
    return np.asarray(getattr(q, "value", q), np.float64)


m = Multi3dOut(directory=RUN)
m.readall()
g, a = m.geometry, m.atmos
nx, ny, nz = g.nx, g.ny, g.nz
os.makedirs(O + "H", exist_ok=True)
with open(O + "mesh", "w") as f:
    for n, v in ((nx, value(g.x)), (ny, value(g.y)), (nz, value(g.z))):
        f.write(f"{n}\n" + " ".join(f"{x:.6e}" for x in v) + "\n")
with open(O + "atm3d", "wb") as f:
    for name, scale in (("ne", 1.0), ("tg", 1.0), ("vx", 1e-5), ("vy", 1e-5), ("vz", 1e-5), ("rho", 1.0)):
        cube = np.asarray(getattr(a, name), np.float32) * np.float32(scale)          # (x, y, z)
        np.ascontiguousarray(cube.transpose(2, 1, 0)).astype("<f4").tofile(f)        # (z, y, x)
link = O + "H/out_pop"
if not os.path.lexists(link):
    os.symlink(RUN + "/out_pop", link)
print("480m3d", nx, ny, nz, "z", value(g.z).min() / 1e8, value(g.z).max() / 1e8, "Mm")
