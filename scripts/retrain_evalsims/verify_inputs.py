"""Check every snapshot directory of the retrain (data/bifrost_data, a link farm) before the datasets are built: Multi3D
populations, mesh and atm3d agree in shape and heights, populations are finite and positive, and the atm3d is the
atmosphere Multi3D solved (out_atm, where the run has it).
usage: python verify_inputs.py DATA SIM/SNAP:ATOM ...   (DATA: make_link_farm.sh's, holding bifrost_data/)"""
import os
import sys

import numpy as np
from helita.sim.multi3d import Multi3dAtmos, Multi3dOut

D = os.path.join(sys.argv[1], "bifrost_data")


def read_mesh(path):
    f = open(path).read().split()
    nx = int(f[0]); x = np.array(f[1:1 + nx], float)
    ny = int(f[1 + nx]); y = np.array(f[2 + nx:2 + nx + ny], float)
    nz = int(f[2 + nx + ny]); z = np.array(f[3 + nx + ny:3 + nx + ny + nz], float)
    return x, y, z


def check(sim, snap, atom):
    d = os.path.join(D, sim, snap)
    print(f"== {sim}/{snap} {atom}: {os.path.realpath(os.path.join(d, atom))}", flush=True)
    m = Multi3dOut(directory=os.path.join(d, atom), printinfo=False)
    m.readinput(); m.readpar(); m.readnu(); m.readn()
    g = m.geometry
    nx, ny, nz = g.nx, g.ny, g.nz
    zg = np.asarray(g.z, float)
    inp = m.theinput
    print(f"  multi3d.input: atmosid {inp.get('atmosid')!r} atom {inp.get('atom')!r} solver {inp.get('solver')} "
          f"convlim {inp.get('convlim')} maxiter {inp.get('maxiter')}; grid {nx} x {ny} x {nz}")
    x, y, z = read_mesh(os.path.join(d, "mesh"))
    ok = (len(x), len(y), len(z)) == (nx, ny, nz)
    dz = np.abs(z - zg).max() / np.abs(zg).max() if ok else np.nan
    print(f"  mesh {len(x)} x {len(y)} x {len(z)}: {'same grid' if ok else 'GRID DIFFERS'}; max |z_mesh - z_out_par| / "
          f"max|z| = {dz:.2e}; dx {np.diff(x).mean():.4g}, dy {np.diff(y).mean():.4g} (mesh units), "
          f"dx spread / dx {np.ptp(np.diff(x)) / np.diff(x).mean():.1e}")
    size = os.path.getsize(os.path.join(d, "atm3d"))
    print(f"  atm3d {size} bytes, 6 x nx x ny x nz x 4 = {6 * nx * ny * nz * 4}: {'ok' if size == 6 * nx * ny * nz * 4 else 'SIZE DIFFERS'}")
    n, ns = m.atom.n, m.atom.nstar
    print(f"  populations {n.shape}, nstar {ns.shape}")
    sl = (slice(None, None, 3), slice(None, None, 3))
    for name, a in (("n", n), ("nstar", ns)):
        s = np.asarray(a[sl])
        print(f"  {name}: finite {np.isfinite(s).mean():.6f}, > 0 {(s > 0).mean():.6f}, "
              f"log10 range per level {[(round(float(np.log10(s[..., i][s[..., i] > 0].min())), 1), round(float(np.log10(s[..., i].max())), 1)) for i in range(s.shape[-1])]}")
    a = Multi3dAtmos(os.path.join(d, "atm3d"), nx, ny, nz)
    for name in ("temp", "ne", "rho", "vz"):
        v = np.asarray(getattr(a, name)[sl])
        print(f"  atm3d {name}: finite {np.isfinite(v).mean():.6f}, range {v.min():.3e} .. {v.max():.3e}")
    if os.path.exists(os.path.join(d, atom, "out_atm")):
        m.readatmos()
        for mine, theirs in (("temp", "tg"), ("ne", "ne"), ("rho", "rho"), ("vz", "vz")):
            u = np.asarray(getattr(a, mine)[sl], float)
            w = np.asarray(getattr(m.atmos, theirs)[sl], float)
            if mine == "vz":   # atm3d in km/s, out_atm in cm/s
                scale = np.sum(u * w) / np.sum(u * u)
                rel = np.abs(u * scale - w) / np.abs(w).max()
                print(f"  atm3d vs out_atm vz: out_atm / atm3d = {scale:.6g}, max |diff| / max|vz| after scaling {rel.max():.2e}")
                continue
            rel = np.abs(u - w) / np.maximum(np.abs(w), 1e-30)
            print(f"  atm3d vs out_atm {mine}: max rel diff {rel.max():.2e}, median {np.median(rel):.2e}")
    else:
        print("  no out_atm in the run directory: atm3d not compared")


for arg in sys.argv[2:]:
    snapshot, atom = arg.split(":")
    sim, snap = snapshot.split("/")
    check(sim, snap, atom)
