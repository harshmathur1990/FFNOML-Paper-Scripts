"""Forward.jl (bifrost mode) inputs for the H-alpha references of nw072100 695 and sw072050 70: the snapshot atmospheres
the FFNO forward runs used (bifrost_data/<sim>/<snap>, 720 x 720 and 1440 x 1440 columns, 1116 heights) at the columns
and heights of Viggo Hansteen's Multi3D H I runs (every second column; 868 and 668 of the 1116 heights), with H/out_pop
linking his converged populations. Forward.jl synthesises each column on its own, so this is the Multi3D-population
synthesis at every column of those runs.
usage: python make_additional_snapshot_inputs.py"""
import os

import numpy as np

B = "/mn/stornext/d9/data/harshm/data/bifrost_data/"
VIGGO = "/mn/stornext/d19/RoCS/viggoh/3d/"
# output directory: (snapshot directory, Multi3D H I run, column stride)
SNAPSHOTS = {
    "nw072100/695m3d": ("nw072100/695", "nw072100_alt/thick/h/695", 2),
    "sw072050/70m3d": ("sw072050/70", "sw072050/thick/h/070", 2),
}


def read_mesh(path):
    f = open(path).read().split()
    nx = int(f[0]); x = f[1:1 + nx]
    ny = int(f[1 + nx]); y = f[2 + nx:2 + nx + ny]
    nz = int(f[2 + nx + ny]); z = f[3 + nx + ny:3 + nx + ny + nz]
    return x, y, z


def multi3d_heights(run):
    """Heights (cm) of the Multi3D run, from its multi3d.input dimensions and out_par geometry."""
    from helita.sim.multi3d import Multi3dOut
    m = Multi3dOut(directory=VIGGO + run)
    m.readinput()
    m.readpar()
    g = m.geometry
    return np.asarray(getattr(g.z, "value", g.z), float), g.nx, g.ny


for out, (src, run, stride) in SNAPSHOTS.items():
    S, O = B + src + "/", B + out + "/"
    os.makedirs(O + "H", exist_ok=True)
    x, y, z = read_mesh(S + "mesh")
    zm, mnx, mny = multi3d_heights(run)
    zs = np.array(z, float)
    k = np.array([int(np.argmin(np.abs(zs - v))) for v in zm])
    assert np.abs(zs[k] - zm).max() < 1e-3 * np.abs(zm).max(), "a Multi3D height is not one of the snapshot's"
    xs, ys = x[::stride], y[::stride]
    assert (len(xs), len(ys)) == (mnx, mny), (len(xs), len(ys), mnx, mny)
    with open(O + "mesh", "w") as g:
        for n, v in ((len(xs), xs), (len(ys), ys), (len(k), [z[i] for i in k])):
            g.write(f"{n}\n" + " ".join(v) + "\n")
    atm = np.memmap(S + "atm3d", dtype="<f4", mode="r").reshape(6, len(z), len(y), len(x))
    with open(O + "atm3d", "wb") as g:
        for var in range(6):
            np.ascontiguousarray(atm[var][k][:, ::stride, ::stride]).tofile(g)
    link = O + "H/out_pop"
    if not os.path.lexists(link):
        os.symlink(VIGGO + run + "/out_pop", link)
    expected = 12 * mnx * mny * len(k) * 4
    print(out, "columns", mnx, "x", mny, "heights", len(k), "of", len(z),
          "; out_pop", os.path.getsize(link), "bytes, >= 12 arrays:", os.path.getsize(link) >= expected, flush=True)
