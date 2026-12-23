"""Training and validation datasets of the zaug fine-tune on the paper's evaluation simulations, built as pipeline.py
--build does (load_multi3d_blocks, build_dataset_ffno: 40 x 40 patches, stride 20), with two differences:

1. Both are normalized with zaug's own statistics (its training dataset, reference/datasets/final66_6+6), not with
   statistics of the new training set, since the fine-tune starts from zaug's weights; they are checked against the
   normalization_stats stored in zaug's checkpoint first.
2. Of each Multi3D run only multi3d.input, out_par, out_nu and out_pop are read (the populations and heights the
   build uses): the Ca II subgrid runs (695sub3, 70sub5) were downloaded without out_atm and out_rtq.

The section's environment is learning_curve_eagle7.py prepare's (env_for: its splits, atom, data_dir, and STAGE/<section>
as the run directory), with the FFNOML code of FFNOML_DIR; the datasets go to STAGE/<section>/IO with prepared.json, as
learning_curve_eagle7.py upload expects them.
usage (eagle7): FFNOML_DIR=<FFNOML checkout, branch retrain-evalsims> python build_datasets.py INI SECTION \
                    ZAUG_TRAIN_DATASET ZAUG_CHECKPOINT"""
import json
import os
import subprocess
import sys

import numpy as np
import torch
from helita.sim.multi3d import Multi3dOut

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learning_curve_eagle7 import env_for  # noqa: E402
from submit_learning_curve import REPO, read_experiments  # noqa: E402

ini, section, stat_file, checkpoint = sys.argv[1:5]
e = read_experiments(ini, [section])[section]
run = os.path.join(os.path.abspath(e["stage"]), section)
os.environ.update(env_for(e, run))
sys.path.insert(0, REPO)
from ffno import config, pipeline  # noqa: E402
from ffno.ffnonet import build_dataset_ffno, read_normalization  # noqa: E402
from ffno.train_utils import get_checkpoint_normalization  # noqa: E402

print(f"{section}: {e['atoms']}, code {REPO}, data {config.DATA_DIR}, run {config.RUN_DIR}", flush=True)


def read_populations_only(self):
    self.readinput()
    self.readpar()
    self.readnu()
    self.readn()


Multi3dOut.readall = read_populations_only

stats = read_normalization(stat_file)
ckpt = get_checkpoint_normalization(torch.load(checkpoint, map_location="cpu", weights_only=False))
for name, a in zip(("mean_X", "std_X", "mean_Y", "std_Y"), stats):
    b = np.asarray(ckpt[name])
    print(f"{name}: {np.asarray(a)}  (checkpoint max |diff| {np.abs(np.asarray(a) - b).max():.2e})", flush=True)
    if not np.array_equal(np.asarray(a, np.float32), b.astype(np.float32)):
        sys.exit(f"{name} of {stat_file} differs from the checkpoint's {checkpoint}")

os.makedirs(config.IODIR, exist_ok=True)
for entries, path in ((config.MULTI3D_TRAIN_DATA, config.TRAIN_FILE), (config.MULTI3D_VAL_DATA, config.TEST_FILE)):
    print(f"building {path}\n  from " + ", ".join(f"{e['SIM']}/{e['SNAP']}" for e in entries), flush=True)
    if os.path.exists(path):
        print("  exists, kept", flush=True)
        continue
    m = pipeline.load_multi3d_blocks(entries)
    build_dataset_ffno(m["temp_list"], m["vx_list"], m["vy_list"], m["vz_list"], m["ne_list"], m["lte_list"],
                       m["nlte_list"], m["rho_list"], m["z_list"], m["dx_list"], m["dy_list"], save_path=path,
                       chi=config.chi, lines=config.lines, wave=config.wave, levels=config.levels, patch=config.PATCH,
                       stride=config.STRIDE, scales=config.SCALES, stat_file=stat_file)
    del m

prepared = {"datasets": {os.path.relpath(p, run): os.path.getsize(p) for p in (config.TRAIN_FILE, config.TEST_FILE)},
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                     stdout=subprocess.PIPE, universal_newlines=True).stdout.strip(),
            "normalization_from": os.path.realpath(stat_file)}
with open(os.path.join(run, "prepared.json"), "w") as f:
    json.dump(prepared, f, indent=1)
print(json.dumps(prepared, indent=1))
