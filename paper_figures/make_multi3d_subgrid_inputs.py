"""Multi3D inputs for H I references of nw072100 695 and sw072050 70 with the setup of the training data (atom.h6_tiago2,
the original Multi3D, run on Betzy), within its limits there: at most 350 x 350 columns and 450 heights. From the native
snapshots the FFNO forward runs used (bifrost_data/<sim>/<snap>: 720 x 720 and 1440 x 1440 columns, 1116 heights):
every third column of nw072100 695 (240 x 240 at 300 km) and every fifth of sw072050 70 (288 x 288 at 250 km), and the
450 native heights from -1.0 Mm up (to 12.5 Mm, spacing 21-55 km), so the vertical resolution is the native one.
Writes bifrost_data/nw072100/695sub3 and sw072050/70sub5 (mesh, atm3d), the inputs of both Multi3D and the FFNO.
usage: python make_multi3d_subgrid_inputs.py"""
import os

import numpy as np

B = "/mn/stornext/d9/data/harshm/data/bifrost_data/"
NZ = 450
Z_BOTTOM_CM = -1.0e8
# output directory: (native snapshot directory, column stride)
SUBGRIDS = {"nw072100/695sub3": ("nw072100/695", 3), "sw072050/70sub5": ("sw072050/70", 5)}


def read_mesh(path):
    f = open(path).read().split()
    nx = int(f[0]); x = f[1:1 + nx]
    ny = int(f[1 + nx]); y = f[2 + nx:2 + nx + ny]
    nz = int(f[2 + nx + ny]); z = f[3 + nx + ny:3 + nx + ny + nz]
    return x, y, z


for out, (src, stride) in SUBGRIDS.items():
    S, O = B + src + "/", B + out + "/"
    os.makedirs(O, exist_ok=True)
    x, y, z = read_mesh(S + "mesh")
    zc = np.array(z, float)
    # the NZ native heights at and above Z_BOTTOM_CM, in the mesh's own order
    above = np.where(zc >= Z_BOTTOM_CM - 1.0)[0]
    k = np.sort(above[np.argsort(zc[above])][:NZ])          # index order is the mesh's height order
    xs, ys = x[::stride], y[::stride]
    with open(O + "mesh", "w") as g:
        for n, v in ((len(xs), xs), (len(ys), ys), (len(k), [z[i] for i in k])):
            g.write(f"{n}\n" + " ".join(v) + "\n")
    atm = np.memmap(S + "atm3d", dtype="<f4", mode="r").reshape(6, len(z), len(y), len(x))
    with open(O + "atm3d", "wb") as g:
        for var in range(6):
            np.ascontiguousarray(atm[var][k][:, ::stride, ::stride]).tofile(g)
    zk = zc[k] / 1e8
    print(out, f"{len(xs)} x {len(ys)} x {len(k)}", f"dx {(float(x[stride]) - float(x[0])) / 1e5:.0f} km",
          f"z {zk.min():.2f} to {zk.max():.2f} Mm, first {zk[0]:.2f}", flush=True)
