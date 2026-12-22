"""
The GNN 6x6 model (graphnet_nlte branch ffnoml-multisnap, FFNO's six inputs) on every column of a Bifrost snapshot of the
FNOML paper, from its Multi3D atmosphere (atm3d) as make_snapshot.py of analysis/gnn_ffnoml_6x6_20261216 prepares the
training snapshots: T, v, n_e, rho in SI units, z upwards, heights above the mean tau500 = 1 of the Ca run, the cube
padded periodically by the stencil reach, the hop the pixel count closest to hop_km (gnn_train.py load_snapshot).
Predictions on the [dataset] grid of the checkpoint (dense:125), saved as the network's log10(fractions + log_offset) (z, y, x, level).

    python predict.py CHECKPOINT ATOM SIM SNAP OUT.npz DEVICE       (MAX_COLUMNS=n: the first n columns only, a test)

COLUMNS=a:b predicts columns a to b-1 only (in the order of the dataset's sample centres), the others stay 0, so that the
columns of a large snapshot can be split over GPUs and merged. TAU_SNAP=SNAP takes tau500 for the reference height from
another snapshot of the simulation with the same heights (nw072100 s481full, which has no tau500: s481, every third point).
"""
import os, sys, multiprocessing
import numpy as np, torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from graphnet import EncodeProcessDecode
from Dataset import EfficientDataset
from normalization import normalize_features_with_params
from vertical_grids import fixed_grid, ZTAU51_BIFROST

ckpt_path, atom, sim, snap, out, device = sys.argv[1:7]
device = torch.device(device)
SRC = f'/mn/stornext/d9/data/harshm/data/bifrost_data/{sim}/{snap}'
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
config = ckpt['config']
assert config['data']['atom'] == atom and list(ckpt['features_labels']) == ['vel', 'temp', 'ne', 'rho'], ckpt['features_labels']

m = open(f'{SRC}/mesh').read().split()
nx = int(m[0]); x = np.array(m[1:1 + nx], float); ny = int(m[1 + nx]); nz = int(m[2 + nx + ny])
z = np.array(m[3 + nx + ny:3 + nx + ny + nz], float) / 1e8                  # [Mm], top first
pixel_Mm = (x[1] - x[0]) / 1e8
atm = np.fromfile(f'{SRC}/atm3d', dtype='<f4').reshape(-1, nz, ny, nx)      # ne, T, vx, vy, vz, rho: cm^-3, K, km/s, g cm^-3
up = lambda a: np.ascontiguousarray(a[::-1], dtype=np.float32)[..., None]
features = [np.concatenate([up(atm[2] * 1e3), up(atm[3] * 1e3), up(atm[4] * 1e3)], -1), up(atm[1]), up(atm[0] * 1e6),
            up(atm[5] * 1e3)]
del atm
TSRC = f'/mn/stornext/d9/data/harshm/data/bifrost_data/{sim}/{os.environ.get("TAU_SNAP", snap)}'
mt = open(f'{TSRC}/mesh').read().split()
tnx = int(mt[0]); tny = int(mt[1 + tnx]); tnz = int(mt[2 + tnx + tny])
tz = np.array(mt[3 + tnx + tny:3 + tnx + tny + tnz], float) / 1e8
tau = np.memmap(f'{TSRC}/CA/tau500', dtype='<f4', mode='r', order='F', shape=(tnx, tny, tnz))
lt = np.log10(np.asarray(tau, dtype=np.float64)).reshape(-1, tnz)
z1 = float(np.mean([np.interp(0.0, c[np.argsort(c)], tz[np.argsort(c)]) for c in lt]))
z_native = z[::-1] - z1                                                     # above this snapshot's tau500 = 1 [Mm]

xdim, ydim = config['dataset']['x_range_graph'], config['dataset']['y_range_graph']
stride = max(1, int(round(config['data']['hop_km'] / (pixel_Mm * 1e3))))
pad = max(xdim, ydim) * stride
wrap = lambda a: np.pad(a, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode='wrap')
features = [wrap(f) for f in normalize_features_with_params(features, ckpt['features_labels'], ckpt['feature_norm_params'])]
z_levels = fixed_grid(config['dataset']['grid'], z_native[0], z_native[-1])
ds = EfficientDataset(features, None, z_native, pixel_Mm, xdim, ydim, z_levels=z_levels, split='full', max_stride=stride,
                      stencil_radius=config['dataset']['stencil_radius'], edge_radius_Mm=config['dataset']['edge_radius_Mm'],
                      central_reach_Mm=config['dataset']['central_reach_Mm'], log_offset=config['normalization']['log_offset'])
del features
assert (ds.x0, ds.x1, ds.y0, ds.y1) == (pad, pad + nx, pad, pad + ny)
n_columns = int(os.environ.get('MAX_COLUMNS', nx * ny))       # a test on the first columns only
c0, c1 = map(int, os.environ.get('COLUMNS', f'0:{n_columns}').split(':'))
ds.sample_centers = ds.sample_centers[c0:min(c1, n_columns)]
n_columns = len(ds.sample_centers)
edges = ds.template['edge_index'].shape[1]
batch = max(1, min(48, int(48 * 140000 / edges)))
loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=min(8, multiprocessing.cpu_count()))

model = EncodeProcessDecode(**config['model']).to(device)
model.load_state_dict(ckpt['state_dict'])
model.eval()
pred = np.zeros((len(z_levels), ny, nx, config['model']['output_size']), np.float32)
i = 0
with torch.no_grad():
    for data in tqdm(loader, mininterval=30):
        out_ = model(data.x.to(device), data.edge_attr.to(device), data.edge_index.to(device), data.u.to(device),
                     data.batch.to(device))
        cols = out_[data.central_mask.to(device)].cpu().numpy().reshape(-1, len(z_levels), pred.shape[-1])
        for c in cols:
            ix, iy = ds.sample_centers[i]
            pred[:, iy - pad, ix - pad] = c
            i += 1
assert i == n_columns == len(ds.sample_centers)
np.savez(out, log_fractions=pred, log_offset=config['normalization']['log_offset'], z_levels=z_levels, z_native=z_native, z1=z1, columns=(c0, c0 + n_columns), stride=stride, pixel_Mm=pixel_Mm,
         epoch=ckpt['epoch'], weights=ckpt['weights'], best_dex=ckpt['best_dex'])
print(f'{atom} {sim} {snap}: {nx} x {ny} x {nz}, hop {stride} px = {stride * pixel_Mm * 1e3:.0f} km, {len(z_levels)} levels, '
      f'z1 {z1:.4f} Mm, columns {c0}:{c0 + n_columns}, checkpoint epoch {ckpt["epoch"]} ({ckpt["weights"]})')
