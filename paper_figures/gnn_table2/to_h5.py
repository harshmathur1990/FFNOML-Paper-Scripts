"""
Merges the column chunks of predict.py (pred/<ATOM>_<sim>_<snap>_<a>-<b>.npz) of a snapshot, scores delta and writes the
populations as the FFNO prediction file Forward.jl reads in ml mode: training_FFNO3D_zscale_expand_lognlte/
output_3D_sim_s5_<sim>_<snap>_FFNO3D_<ATOM>.hdf5, nlte_populations (nx, ny, nz, 6) in m^-3 on the native Multi3D grid, z in
mesh order. As models/gnn_ffnoml_6x6/eval/table2/score.py and gnn_ffnoml_6x6_forward_CA_20261217/to_h5.py: the GNN
log10(fraction + log_offset) interpolated linearly in height to the native levels, the offset removed, times the Multi3D total
of the six levels of the voxel; delta = |n_pred - n_M3D| / n_M3D over all voxels and levels (median, P10, P90), written to
delta_<ATOM>_<sim>_<snap>.json with the per-level medians.

    python to_h5.py ATOM SIM_SNAP ...
"""
import sys, glob, json, numpy as np, h5py
sys.path.insert(0, '/mn/stornext/d9/data/harshm/data/ffnoml/models/gnn_ffnoml_6x6/code')
from vertical_grids import to_levels
R = '/mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_table2_cont_off30_20261222'
B = '/mn/stornext/d9/data/harshm/data/bifrost_data'

atom = sys.argv[1]
for name in sys.argv[2:]:
    sim, snap = name.rsplit('_', 1)
    files = sorted(glob.glob(f'{R}/pred/{atom}_{name}_*.npz'), key=lambda f: int(f.rsplit('_', 1)[1].split('-')[0]))
    lf = None
    for fn in files:
        p = np.load(fn)
        part = p['log_fractions']
        done_part = (part != 0).any(axis=(0, 3))
        if lf is None:
            lf = np.zeros(part.shape, np.float64); done = np.zeros(done_part.shape, int); meta = p
        assert int(done_part.sum()) == int(np.diff(p['columns'])[0]), fn
        lf[:, done_part] = part[:, done_part]
        done += done_part
    assert (done == 1).all(), f'{name}: columns predicted {done.min()}..{done.max()} times'
    nzg, ny, nx, nl = lf.shape
    nz = len(meta['z_native'])
    pop = np.memmap(f'{B}/{sim}/{snap}/{atom}/out_pop', dtype='<f4', mode='r', order='F', shape=(nx, ny, nz, 2 * nl + 1))
    true = np.asarray(pop[..., :nl], dtype=np.float64).transpose(2, 1, 0, 3)[::-1]   # (z up, y, x, level), cm^-3
    frac = to_levels(lf.reshape(nzg, -1), meta['z_levels'], meta['z_native']).reshape(nz, ny, nx, nl)
    del lf
    pred = np.maximum(10.0 ** frac - float(meta['log_offset']), 0.0) * true.sum(-1, keepdims=True)
    del frac
    ok = np.isfinite(pred) & (true > 0)
    d = np.abs(pred[ok] - true[ok]) / true[ok]
    res = dict(atom=atom, name=name, median=float(np.median(d)), p10=float(np.percentile(d, 10)), p90=float(np.percentile(d, 90)),
               voxels=int(ok.sum()), excluded=int((~ok).sum()), zero=int((pred[ok] == 0).sum()), chunks=len(files),
               grid=[nx, ny, nz], hop_px=int(meta['stride']), hop_km=float(meta['stride'] * meta['pixel_Mm'] * 1e3), z1_Mm=float(meta['z1']),
               epoch=int(meta['epoch']), weights=str(meta['weights']),
               per_level_median=[float(np.median(np.abs(pred[..., l] - true[..., l])[ok[..., l]] / true[..., l][ok[..., l]])) for l in range(nl)])
    del d, ok
    json.dump(res, open(f'{R}/delta_{atom}_{name}.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)
    out = np.ascontiguousarray(pred[::-1].transpose(2, 1, 0, 3) * 1e6, dtype=np.float32)      # (x, y, z mesh order, level), m^-3
    del pred, true
    with h5py.File(f'{R}/training_FFNO3D_zscale_expand_lognlte/output_3D_sim_s5_{name}_FFNO3D_{atom}.hdf5', 'w') as f:
        f.create_dataset('nlte_populations', data=out)
