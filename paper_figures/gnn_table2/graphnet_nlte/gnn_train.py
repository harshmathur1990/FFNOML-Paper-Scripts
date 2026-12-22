# gnn_train.py
# python gnn_train.py [conf.dat] [seed]

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from graphnet import *
from configobj import ConfigObj
from Dataset import *
from normalization import normalize_pops, normalize_features, normalize_features_with_params, lte_log_fractions, \
    calculate_mean_std, CLIP
from vertical_grids import fixed_grid, ZTAU51_BIFROST
import matplotlib.pyplot as plt
import os, sys, time, shutil, json
from datetime import datetime
import multiprocessing

# Use unrepr=True to automatically convert strings to int, float, lists, etc.
conf_path = sys.argv[1] if len(sys.argv) > 1 else 'conf.dat'
config = ConfigObj(conf_path, unrepr=True)
if len(sys.argv) > 2:
    config['system']['seed'] = int(sys.argv[2])
seed = config['system']['seed']

gpu = config['system']['gpu']
cuda_available = torch.cuda.is_available()
device = torch.device(f"cuda:{gpu}" if cuda_available else "cpu")
print(f"CUDA available: {cuda_available}")
print(f"Using device: {device}\n")
torch.manual_seed(seed)
np.random.seed(seed)
if cuda_available:
    torch.cuda.set_per_process_memory_fraction(config['system']['gpu_memory_fraction'], device)

lr = config['training']['lr']
batch_size = config['training']['batch_size']
# gradient accumulation: every optimizer step takes batch_size graphs in accum_steps micro-batches (smaller GPUs)
accum_steps = config['training'].get('accum_steps', 1)
assert batch_size % accum_steps == 0, 'batch_size must be a multiple of accum_steps'
micro_batch_size = batch_size // accum_steps
n_epochs = config['training']['n_epochs']
savedir = f"{config['training']['savedir'].rstrip('/')}_seed{seed}/"
smooth = config['training']['smooth']
valid_guard = config['training']['valid_guard']
weight_decay = config['training']['weight_decay']
warmup_epochs = config['training']['warmup_epochs']
grad_clip = config['training']['grad_clip']
ema_decay = config['training']['ema_decay']
relevance_threshold = config['training']['relevance_threshold']
coronal_weight = config['training']['coronal_weight']
time_format = "%Y.%m.%d-%H:%M:%S"

log_offset = config['normalization']['log_offset']
nlev = config['data']['nlev']
atom = config['data'].get('atom', 'CA')
xdim, ydim = config['dataset']['x_range_graph'], config['dataset']['y_range_graph']
level_names = {'CA': ['4s', '3d32', '3d52', '4p12', '4p32', 'CaIII'], 'H': ['n1', 'n2', 'n3', 'n4', 'n5', 'HII']}[atom]

# 'vel' must stay the first input: Dataset.py rotates the inputs 0 and 1 (vx, vy). [data] inputs (several snapshots
# only): e.g. ['vel', 'temp', 'ne', 'rho'], the six inputs of the FFNO (log T, v, log n_e, log rho)
features_labels = config['data'].get('inputs', ['vel', 'temp', 'rho', 'press', 'lte'])
assert features_labels[0] == 'vel'
features_labels_expanded = sum([['vx', 'vy', 'vz'] if f == 'vel' else [f'lte_{n}' for n in level_names] if f == 'lte'
                                else [f] for f in features_labels], [])
assert len(features_labels_expanded) == config['model']['node_input_size'], features_labels_expanded
dataset_common = {
    'xdim': xdim,
    'ydim': ydim,
    'stencil_radius': config['dataset']['stencil_radius'],
    'edge_radius_Mm': config['dataset']['edge_radius_Mm'],
    'central_reach_Mm': config['dataset']['central_reach_Mm'],
    'log_offset': log_offset,
}


SNAPSHOT_FILES = {'vel': ('veloc.dat', 3), 'temp': ('temp.dat', 1), 'ne': ('ne.dat', 1), 'rho': ('mass.dat', 1),
                  'press': ('press.dat', 1), 'lte': (f'lte_{atom}.dat', 6)}


def load_snapshot(name):
    """
    One snapshot of [data] root (make_snapshot.py): float32 (z, y, x, c) cubes, z upwards, SI units, populations in
    cm^-3, heights above its own tau500 = 1 (grid.npz z - ZTAU51_BIFROST), not padded. The horizontal hop of the graphs
    is the pixel count closest to hop_km (training: 1 to that many pixels).
    """
    d = f"{config['data']['root']}/{name}"
    man = json.load(open(f'{d}/MANIFEST.json'))
    nz, ny, nx = man['nz'], man['ny'], man['nx']
    load = lambda f, nc: np.array(np.memmap(f'{d}/{f}', dtype='<f4', mode='r', shape=(nz, ny, nx, nc)))
    stride = max(1, int(round(config['data']['hop_km'] / (man['pixel_Mm'] * 1e3))))
    cube = dict(name=name, pixel_Mm=man['pixel_Mm'], stride=stride,
                z_native=np.load(f'{d}/grid.npz')['z'].astype(np.float64) - ZTAU51_BIFROST,
                features=[load(*SNAPSHOT_FILES[f]) for f in features_labels],
                pops=load(f'pops_{atom}.dat', nlev))
    print(f"{name}: {nx} x {ny} x {nz}, {man['pixel_Mm'] * 1e3:.1f} km, hop {stride} px = "
          f"{stride * man['pixel_Mm'] * 1e3:.0f} km, z {cube['z_native'][0]:.2f} to {cube['z_native'][-1]:.2f} Mm")
    return cube


def snapshot_dataset(cube, feature_norm_params, train):
    """
    The cube normalized and padded periodically by the stencil reach (Bifrost boxes are periodic), so that split
    'full' is every column of the box. Training: random geometry; validation: the [dataset] grid and valid_columns
    columns of the box drawn once (seed 0).
    """
    pad = max(xdim, ydim) * cube['stride']
    wrap = lambda a: np.pad(a, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode='wrap')
    features = [wrap(f) for f in normalize_features_with_params(cube.pop('features'), features_labels, feature_norm_params)]
    targets = [wrap(normalize_pops(cube.pop('pops'), log_offset=log_offset)[0].astype(np.float32))]
    z = cube['z_native']
    geometry = dict(random_geometry=True) if train else dict(z_levels=fixed_grid(config['dataset']['grid'], z[0], z[-1]))
    ds = EfficientDataset(features, targets, z, cube['pixel_Mm'], split='full', max_stride=cube['stride'],
                          **geometry, **dataset_common)
    if not train:
        keep = np.random.default_rng(0).choice(len(ds), size=min(config['dataset']['valid_columns'], len(ds)), replace=False)
        ds.sample_centers = [ds.sample_centers[i] for i in np.sort(keep)]
    return ds


if 'train_snapshots' in config['data']:
    # ---- Several snapshots: training on every column of the training snapshots, validation on the others ----
    t0 = time.time()
    train_cubes = [load_snapshot(s) for s in config['data']['train_snapshots']]
    # one normalization fitted on every voxel of the training snapshots together
    means, stds = calculate_mean_std([[c['features'][i] for c in train_cubes] for i in range(len(features_labels))],
                                     features_labels)
    feature_norm_params = {'means': means, 'stds': stds, 'clip': CLIP}
    datast_train = torch.utils.data.ConcatDataset([snapshot_dataset(c, feature_norm_params, True) for c in train_cubes])
    del train_cubes
    datast_test = torch.utils.data.ConcatDataset([snapshot_dataset(load_snapshot(s), feature_norm_params, False)
                                                  for s in config['data']['valid_snapshots']])
    print(f"Training: {len(datast_train)} columns of {len(config['data']['train_snapshots'])} snapshots; validation: "
          f"{len(datast_test)} columns of {len(config['data']['valid_snapshots'])} snapshots ({time.time() - t0:.0f} s)")
    print('#'*60+'\n')
else:
    datadir = config['data']['datadir']
    grid_file = config['data']['grid_file']
    nx = config['data']['nx']
    ny = config['data']['ny']
    nz = config['data']['nz_orig']
    pixel_Mm = config['data']['pixel_Mm']

    # ---- memory–mapped arrays ----
    pops = np.memmap(f'{datadir}/AR_385_CaII_5L_pops.dat', dtype='<f4', mode='r', shape=(nz, ny, nx, nlev))
    temp = np.memmap(f'{datadir}/AR_385_temp.dat',dtype='<f4',mode='r',shape=(nz, ny, nx, 1))
    vel = np.memmap(f'{datadir}/AR_385_veloc.dat',dtype='<f4',mode='r',shape=(nz, ny, nx, 3))
    n_e = np.memmap(f'{datadir}/AR_385_ne.dat', dtype='<f4', mode='r', shape=(nz, ny, nx, 1))
    rho = np.memmap(f'{datadir}/AR_385_mass.dat', dtype='<f4', mode='r',shape=(nz, ny, nx, 1))
    press = np.memmap(f'{datadir}/AR_385_press.dat',dtype='<f4', mode='r', shape=(nz, ny, nx, 1))

    print('Populations shape:\t', pops.shape)
    print('Temperature shape:\t', temp.shape)
    print('Velocity shape:\t\t', vel.shape)
    print('N_elec shape:\t\t', n_e.shape)
    print('Rho shape:\t\t', rho.shape)
    print('Press shape:\t\t', press.shape)
    print('#'*60+'\n')

    # ---- Vertical grids ----
    # The cube stays on its native levels: the training graphs draw their own random levels (Dataset.py), the validation
    # graphs use the fixed grid of the run. Heights above tau500 = 1 [Mm]
    z_native = np.load(grid_file)['z'].astype(np.float64) - ZTAU51_BIFROST
    z_valid = fixed_grid(config['dataset']['grid'], z_native[0], z_native[-1])
    print(f"Native grid: {nz} levels from {z_native[0]:.3f} to {z_native[-1]:.3f} Mm above tau500 = 1")
    print(f"Validation grid {config['dataset']['grid']}: {len(z_valid)} levels")

    # ---- LTE fractions of the levels (an input) from the temperature and the electron density ----
    t0 = time.time()
    if os.path.isfile(f'{datadir}/AR_385_lte.dat'):     # precomputed with lte_log_fractions (machines without Lightweaver)
        lte = np.array(np.memmap(f'{datadir}/AR_385_lte.dat', dtype='<f4', mode='r', shape=(nz, ny, nx, 6)))
    else:
        lte = lte_log_fractions(temp, n_e, log_offset, atom)
    print(f"LTE fractions computed in {time.time() - t0:.0f} s, shape {lte.shape}")
    print('#'*60+'\n')

    # ---- Normalization ----
    features_data = [vel, temp, rho, press, lte]
    normalized_features, feature_norm_params = normalize_features(features_data, features_labels)
    pops_normalized, pop_norm_params = normalize_pops(pops, log_offset=log_offset)

    # ---- Create Datasets ----
    dataset_params = {
        'list_X': normalized_features,
        'list_Y': [pops_normalized],
        'z_native': z_native,
        'pixel_Mm': pixel_Mm,
        'train_ratio': config['dataset']['train_ratio'],
        'max_stride': config['dataset']['max_stride'],
        **dataset_common,
    }
    datast_train = EfficientDataset(**dataset_params, random_geometry=True, split='train')
    datast_test = EfficientDataset(**dataset_params, z_levels=z_valid, split='test')
    del dataset_params, features_data, normalized_features, pops_normalized, pop_norm_params, lte

    # Validate only the held-out columns at least valid_guard pixels away from the training region
    datast_test.sample_centers = [(x, y) for x, y in datast_test.sample_centers
                                  if x >= datast_test.x0 + valid_guard and y >= datast_test.y0 + valid_guard]
    print(f"Validation: {len(datast_test.sample_centers)} held-out columns, x, y >= {datast_test.x0 + valid_guard} (guard {valid_guard} px)")

model_params = config['model']
model = EncodeProcessDecode(**model_params).to(device)
assert model.head_log_offset == log_offset, 'the head offset must be the log_offset of the targets'
print('N. total trainable parameters : {0}\n'.format(sum(p.numel() for p in model.parameters() if p.requires_grad)))

# [training] init_from (optional): continue a finished run from its checkpoint (weights, Adam moments, epoch count and
# histories) with a new warmup + cosine schedule over n_epochs more epochs, peak lr; the normalization must match
init_from = config['training'].get('init_from')
start_epoch, resumed = 0, None
if init_from:
    resumed = torch.load(init_from, map_location=device, weights_only=False)
    model.load_state_dict(resumed['state_dict'])
    for k in ('means', 'stds'):
        for a, b in zip(feature_norm_params[k], resumed['feature_norm_params'][k]):
            assert np.allclose(a, b, rtol=1e-6), f'normalization ({k}) differs from the one of {init_from}'
    assert resumed['features_labels'] == features_labels
    start_epoch = resumed['epoch']
    print(f"Continuing {init_from}: epoch {start_epoch}, {resumed['weights']} weights, "
          f"best held-out RMS {resumed['best_dex']:.5f} dex\n")

# loader_train = DataLoader(datast_train, batch_size=batch_size, shuffle=True)
# loader_test = DataLoader(datast_test, batch_size=batch_size, shuffle=False)

# A fresh random subset of epoch_size_fraction of the training columns every epoch. The workers are forked and read the
# cube of the datasets without copying it
num_workers = min(12, multiprocessing.cpu_count())
sampler = torch.utils.data.RandomSampler(datast_train, num_samples=int(len(datast_train) * config['training']['epoch_size_fraction']))
loader_train = DataLoader(
    datast_train, 
    batch_size=micro_batch_size, 
    sampler=sampler,
    num_workers=num_workers,
    pin_memory=cuda_available, 
    persistent_workers=True
)
loader_test = DataLoader(
    datast_test, 
    batch_size=micro_batch_size * 6, 
    shuffle=False, 
    num_workers=num_workers,
    pin_memory=cuda_available,
    persistent_workers=True
)

print('\n'+'#'*60)
print("Model device:", next(model.parameters()).device)
print('#'*60+'\n')

# ---- Initialize Optimizer, Scheduler, and Loss ----
# AdamW with weight decay on the weight matrices only
decay = [p for p in model.parameters() if p.ndim > 1]
no_decay = [p for p in model.parameters() if p.ndim <= 1]
optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}],
                              lr=lr, betas=(0.9, 0.95), eps=1e-6)
if resumed is not None:
    optimizer.load_state_dict(resumed['optimizer'])
    for group in optimizer.param_groups:              # the new schedule starts from the configured lr
        group['lr'] = group['initial_lr'] = lr
# Stepped once per batch: linear warmup over warmup_epochs, then cosine decay to zero
steps_per_epoch = -(-len(loader_train) // accum_steps)
n_steps = n_epochs * steps_per_epoch
warmup_steps = max(1, int(warmup_epochs * steps_per_epoch))
scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [
    torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps),
    torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_steps - warmup_steps))], milestones=[warmup_steps])

def node_weights(target):
    """w = clip(f / relevance_threshold, 0, 1), never below coronal_weight (f: the fraction of Ca II or H I, the levels
    before the last one, the ion)"""
    return torch.clamp((10.0 ** target[:, :-1]).sum(dim=1) / relevance_threshold, 0.0, 1.0).clamp_min(coronal_weight)

def loss_fn(out, target, norm=None):
    """
    MSE on the log10 fractions, every node weighted by its Ca II (H I) fraction: w = clip(f / relevance_threshold, 0, 1),
    never below coronal_weight, so that the corona, without Ca II (H I), does not dominate.
    norm: the sum of w x n_outputs over the whole batch when out is one micro-batch of it (default: this one)
    """
    w = node_weights(target)
    return (w[:, None] * (out - target) ** 2).sum() / (w.sum() * out.shape[1] if norm is None else norm)

# Exponential moving average of the weights, the decay ramped up as (1 + n) / (10 + n) over the first updates
ema_updates = 0
def ema_avg_fn(averaged_params, current_params, num_averaged):
    decay_n = min(ema_decay, (1.0 + ema_updates) / (10.0 + ema_updates))
    torch._foreach_lerp_(averaged_params, current_params, 1.0 - decay_n)
ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=ema_avg_fn)

def validate(net):
    """Mean loss over the held-out batches and RMS error [dex] over all their central nodes."""
    net.eval()
    loss_sum, sq_sum, n_values = 0.0, 0.0, 0
    with torch.no_grad():
        for data in tqdm(loader_test, desc="Validating"):
            node, edge_attr, edge_index = data.x.to(device), data.edge_attr.to(device), data.edge_index.to(device)
            u, batch, target = data.u.to(device), data.batch.to(device), data.y.to(device)
            central_mask = data.central_mask.to(device)
            out = net(node, edge_attr, edge_index, u, batch)
            out, target = out.squeeze()[central_mask], target.squeeze()[central_mask]
            loss_sum += loss_fn(out, target).item()
            sq_sum += ((out - target) ** 2).sum().item()
            n_values += out.numel()
    return loss_sum / len(loader_test), np.sqrt(sq_sum / n_values)

# ---- Initialize Training State Variables ----
best_loss = float('inf')
best_dex = float('inf')
train_loss, valid_loss, valid_dex, valid_dex_ema, lrs = [], [], [], [], []
if resumed is not None:
    train_loss, valid_loss = resumed['train_loss_history'], resumed['valid_loss_history']
    valid_dex, valid_dex_ema = resumed['valid_dex_history'], resumed['valid_dex_ema_history']
    best_loss = resumed['best_loss']
    del resumed

os.makedirs(savedir, exist_ok=True)
print(f"Saving runned code, checkpoint, and config to {savedir}")
# save a copy of the current code and config for reference
shutil.copy(f'{__file__}', os.path.join(savedir, f'gnn_train_{time.strftime(time_format)}.py'))
shutil.copy(conf_path, os.path.join(savedir, f'conf_{time.strftime(time_format)}.dat'))
shutil.copy('Dataset.py', os.path.join(savedir, f'Dataset_{time.strftime(time_format)}.py'))
shutil.copy('normalization.py', os.path.join(savedir, f'normalization_{time.strftime(time_format)}.py'))
shutil.copy('graphnet.py', os.path.join(savedir, f'graphnet_{time.strftime(time_format)}.py'))
shutil.copy('vertical_grids.py', os.path.join(savedir, f'vertical_grids_{time.strftime(time_format)}.py'))

# ---- Main Training Loop ----
for epoch in range(start_epoch + 1, start_epoch + n_epochs + 1):
    filename = time.strftime(time_format)
    model.train()
    print("\n" + "#" * 80)
    print(f"Epoch {epoch}/{start_epoch + n_epochs}\nt = {filename}\nLR = {scheduler.get_last_lr()}")

    loss_avg = 0.0
    micro = []
    for i_micro, data in enumerate(tqdm(loader_train, desc="Training")):
        micro.append(data)
        if len(micro) < accum_steps and i_micro + 1 < len(loader_train):
            continue
        # the loss of the whole batch: every micro-batch divided by the weights of all of them, so the summed
        # gradients are the ones of one batch of batch_size graphs
        norm = sum(node_weights(d.y.squeeze()[d.central_mask].to(device)).sum() * d.y.shape[-1] for d in micro)
        optimizer.zero_grad()
        loss = 0.0
        for data in micro:
            node, edge_attr, edge_index = data.x.to(device), data.edge_attr.to(device), data.edge_index.to(device)
            u, batch, target = data.u.to(device), data.batch.to(device), data.y.to(device)
            central_mask = data.central_mask.to(device)
            out = model(node, edge_attr, edge_index, u, batch)
            loss_micro = loss_fn(out.squeeze()[central_mask], target.squeeze()[central_mask], norm)
            loss_micro.backward()
            loss = loss + loss_micro.detach()
        micro = []
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        ema.update_parameters(model)
        ema_updates += 1

        loss_avg = smooth * loss.item() + (1.0 - smooth) * loss_avg if loss_avg != 0.0 else loss.item()

    train_loss.append(loss_avg)

    # ------------------- VALIDATION (raw and averaged weights) -------------------
    val_loss_avg, val_dex = validate(model)
    _, val_dex_ema = validate(ema.module)
    valid_loss.append(val_loss_avg)
    valid_dex.append(val_dex)
    valid_dex_ema.append(val_dex_ema)
    print(f"Epoch {epoch} finished with validation loss: {val_loss_avg:.6f}, held-out RMS {val_dex:.5f} dex "
          f"(EMA weights {val_dex_ema:.5f} dex)")

    # The weights of this epoch (raw or EMA, whichever validated better): last.pth every epoch, best.pth when the
    # held-out RMS improves (both overwritten)
    best_loss = min(best_loss, val_loss_avg)
    use_ema = val_dex_ema < val_dex
    checkpoint = {
        'epoch': epoch,
        'state_dict': (ema.module if use_ema else model).state_dict(),
        'weights': 'ema' if use_ema else 'raw',
        'best_loss': best_loss,
        'best_dex': min(best_dex, val_dex, val_dex_ema),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'config': config,
        'features_labels': features_labels,
        'feature_norm_params': feature_norm_params,
        'train_loss_history': train_loss,
        'valid_loss_history': valid_loss,
        'valid_dex_history': valid_dex,
        'valid_dex_ema_history': valid_dex_ema,
    }
    if min(val_dex, val_dex_ema) < best_dex:
        best_dex = min(val_dex, val_dex_ema)
        print(f"New best held-out RMS: {best_dex:.5f} dex ({checkpoint['weights']} weights). Saving model...")
        torch.save(checkpoint, os.path.join(savedir, 'best.pth'))
    torch.save(checkpoint, os.path.join(savedir, 'last.pth'))

    lrs.append(scheduler.get_last_lr())

    # ---- Plotting ----
    plt.figure(figsize=(10, 7))
    plt.plot(train_loss, label='Training Loss')
    plt.plot(valid_loss, label='Validation Loss')
    plt.plot(valid_dex, label='Held-out RMS [dex]')
    plt.plot(valid_dex_ema, label='Held-out RMS, EMA weights [dex]')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(savedir, 'loss.pdf'))
    plt.close()

    plt.figure(figsize=(10, 7))
    plt.plot(lrs, label='Learning Rate')
    # plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(savedir, 'lr.pdf'))
    plt.close()