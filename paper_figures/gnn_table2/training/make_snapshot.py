"""A Bifrost snapshot of the FFNO training/validation set (Multi3D H and Ca II runs) in the layout of graphnet_nlte branch
ffnoml-multisnap (gnn_train.py load_snapshot): float32 memory maps (z, y, x, c), z upwards, SI units, populations in
cm^-3, not padded (gnn_train.py pads periodically).

    python make_snapshot.py SIM SNAP OUTDIR

T, n_e, rho, v from the Multi3D atmosphere (atm3d); the gas pressure of an ideal gas P = (rho / (1.3015 u) + n_e) k T in
every snapshot (on en024048_hion 385 within 4e-4 dex of the FITS lgp at P99); for each atom (H, CA) the six populations
from out_pop (pops_<ATOM>.dat) and the log10 LTE fractions of Lightweaver from T and n_e (lte_<ATOM>.dat,
normalization.lte_log_fractions). grid.npz holds z - z1 + ZTAU51_BIFROST, z1 the mean over the columns of the height of
tau500 = 1 (Multi3D tau500 of the Ca run), so that the GNN code's z - ZTAU51_BIFROST is the height above this snapshot's
tau500 = 1. ne.dat is written for inference; the training does not read it.
"""
import json, os, sys
import numpy as np
from normalization import lte_log_fractions
D = '/mn/stornext/d9/data/harshm/data'
ZTAU51_BIFROST = 0.0613866
sim, snap, out = sys.argv[1:4]
SRC = f'{D}/bifrost_data/{sim}/{snap}'
os.makedirs(out, exist_ok=True)
m = open(f'{SRC}/mesh').read().split()
nx = int(m[0]); x = np.array(m[1:1 + nx], float); ny = int(m[1 + nx]); nz = int(m[2 + nx + ny])
z = np.array(m[3 + nx + ny:3 + nx + ny + nz], float) / 1e8                  # [Mm], top first
dx_Mm = (x[1] - x[0]) / 1e8
atm = np.fromfile(f'{SRC}/atm3d', dtype='<f4').reshape(-1, nz, ny, nx)      # (z, y, x) per quantity: 6 or 12 of them
assert atm.shape[0] in (6, 12), atm.shape
ne, T, vx, vy, vz, rho = (atm[i].astype(np.float64) for i in range(6))     # cm^-3, K, km/s, g cm^-3
assert 1e3 < np.median(T) < 1e7 and 1e-16 < np.median(rho) < 1e-5 and 1e6 < np.median(ne) < 1e19 and np.abs(vz).max() < 1e3, \
    (np.median(T), np.median(rho), np.median(ne), np.abs(vz).max())
P = (rho * 1e3 / (1.3015 * 1.66053907e-27) + ne * 1e6) * 1.380649e-23 * T
tau = np.memmap(f'{SRC}/CA/tau500', dtype='<f4', mode='r', order='F', shape=(nx, ny, nz))
lt = np.log10(np.asarray(tau, dtype=np.float64)).reshape(-1, nz)
z1 = float(np.mean([np.interp(0.0, c[np.argsort(c)], z[np.argsort(c)]) for c in lt]))


def write(name, arrays):
    """(z, y, x, c) float32, z upwards."""
    a = np.stack([np.asarray(v, dtype=np.float32)[::-1] for v in arrays], axis=-1)
    assert np.isfinite(a).all(), name
    mm = np.memmap(f'{out}/{name}', dtype='<f4', mode='w+', shape=a.shape); mm[:] = a; mm.flush()
    return list(a.shape)


shapes = {
    'temp.dat': write('temp.dat', [T]),
    'veloc.dat': write('veloc.dat', [vx * 1e3, vy * 1e3, vz * 1e3]),
    'ne.dat': write('ne.dat', [ne * 1e6]),
    'mass.dat': write('mass.dat', [rho * 1e3]),
    'press.dat': write('press.dat', [P]),
}
T_up = T[::-1, ..., None].astype(np.float32)
ne_up = (ne[::-1, ..., None] * 1e6).astype(np.float32)
checks = {}
for atom in ('H', 'CA'):
    pop = np.memmap(f'{SRC}/{atom}/out_pop', dtype='<f4', mode='r', order='F', shape=(nx, ny, nz, 13))
    n = [np.asarray(pop[..., i]).transpose(2, 1, 0) for i in range(6)]
    assert all((p > 0).all() for p in n), f'{atom}: populations <= 0'
    shapes[f'pops_{atom}.dat'] = write(f'pops_{atom}.dat', n)
    lte = lte_log_fractions(T_up, ne_up, atom=atom)                         # (z up, y, x, 6), already z upwards
    assert np.isfinite(lte).all(), f'{atom}: LTE fractions not finite'
    mm = np.memmap(f'{out}/lte_{atom}.dat', dtype='<f4', mode='w+', shape=lte.shape); mm[:] = lte; mm.flush()
    shapes[f'lte_{atom}.dat'] = list(lte.shape)
    # Lightweaver LTE vs Multi3D's own LTE populations (nstar, out_pop 6-11, fractions floored at 1e-12 as lte) below
    # 20 kK, every 7th column
    nstar = np.stack([np.asarray(pop[::7, ::7, :, 6 + i]).transpose(2, 1, 0)[::-1] for i in range(6)], -1).astype(np.float64)
    cool = T_up[:, ::7, ::7, 0] < 2e4
    d = np.abs(lte[:, ::7, ::7][cool] - np.log10(np.maximum(nstar / nstar.sum(-1, keepdims=True), 1e-12))[cool])
    checks[atom] = dict(lte_vs_nstar_median_dex=np.median(d, 0).round(4).tolist(), lte_vs_nstar_p99_dex=np.percentile(d, 99, 0).round(3).tolist())
z_up = z[::-1]
np.savez(f'{out}/grid.npz', z=z_up - z1 + ZTAU51_BIFROST)
json.dump(dict(sim=sim, snap=snap, source=SRC, shapes=shapes, nx=nx, ny=ny, nz=nz, pixel_Mm=dx_Mm, z_tau1_Mm=z1,
               z_range_above_tau1_Mm=[float(z_up[0] - z1), float(z_up[-1] - z1)],
               pressure='ideal gas, 1.3015 u per heavy particle', checks=checks,
               units=dict(temp='K', veloc='m/s', ne='m^-3', mass='kg m^-3', press='N m^-2', pops='cm^-3')),
          open(f'{out}/MANIFEST.json', 'w'), indent=1)
print(sim, snap, 'n', nx, ny, nz, 'z1', round(z1, 4), checks)
