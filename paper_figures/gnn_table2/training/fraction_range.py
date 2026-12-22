"""log10 fractions of the six levels in the training snapshots (every 4th column): percentiles, the share below 1e-12, and
the same restricted to the nodes the loss weighs fully (Ca II / H I fraction >= 1e-2)."""
import json, numpy as np
D = '/mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_20261216/data'
TRAIN = ['ch012006_836', 'ch012012_hion_910', 'en024048_hion_465', 'nw012023_915', 'qs006003_sap_689', 'cbh24_s0910']
for atom in ('H', 'CA'):
    lf = []
    for s in TRAIN:
        man = json.load(open(f'{D}/{s}/MANIFEST.json'))
        p = np.memmap(f'{D}/{s}/pops_{atom}.dat', dtype='<f4', mode='r', shape=(man['nz'], man['ny'], man['nx'], 6))[:, ::4, ::4]
        p = np.asarray(p, dtype=np.float64).reshape(-1, 6)
        lf.append(np.log10(p / p.sum(1, keepdims=True)))
    lf = np.concatenate(lf)
    full = (10 ** lf[:, :-1]).sum(1) >= 1e-2
    print(f'{atom}: {len(lf)} voxels, {full.mean():.2f} fully weighted')
    for l in range(6):
        q = np.percentile(lf[:, l], [0, 1, 5, 50])
        qf = np.percentile(lf[full, l], [0, 1, 5, 50])
        print(f'  level {l}: all p0/1/5/50 {q.round(1)} below -12 {np.mean(lf[:, l] < -12):.3f} | weighted p0/1/5/50 {qf.round(1)} below -12 {np.mean(lf[full, l] < -12):.3f}')
