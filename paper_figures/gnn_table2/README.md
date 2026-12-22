# Graph network table (FNOML-Paper `tab:gnn`, Appendix `app:gnn`)

The graph network of Vicente Arévalo et al. (2026), trained on the FFNO (zaug) training snapshots, scored as the FFNO in
Table 2 (`tab:metrics`): delta on every voxel and level of the native Multi3D grid, and the line-core NMAE of H-alpha and
Ca II 8542 synthesised with FFNOML/Forward.jl. The scripts name absolute paths: the run folder
`data/ffnoml/analysis/gnn_ffnoml_6x6_table2_cont_off30_20261222` (R), the models and predictions in
`data/ffnoml/models/gnn_ffnoml_6x6` (README there), and the source data in `data/bifrost_data`.

## Training (`training/`, `graphnet_nlte/`)

`graphnet_nlte/` holds the five files of the network, the dataset and the training loop as run, from
github.com/andreuva/graphnet_nlte (MIT, `LICENSE`) with our changes (local branch `ffnoml-multisnap` of
`code_experiments/graphnet_nlte`, commit 5d2340a; also saved with each run in `models/gnn_ffnoml_6x6`).

1. `make_snapshot.py` via `build_all.sh`: the 6 + 6 training and validation snapshots of the zaug split, both atoms.
2. `conf_H.dat`, `conf_CA.dat`: epochs 1-100 (Olivia jobs 3378483 H, 3378484 Ca II; `train_olivia.sbatch`,
   `push_olivia.sh`).
3. `conf_cont_H.dat`, `conf_cont_CA.dat`: epochs 101-200 from the epoch-100 weights, target offset 1e-30 (jobs 3386976,
   3386977; `push_cont_off30.sh`). Their `best.pth` (H epoch 183, Ca II epoch 184) are the networks of the table.

`fraction_range.py` gives the smallest level fractions of the training snapshots, which set the offset.

## Evaluation

1. `predict.py` (via `lane.sh GPU`, one lane per GPU on eagle7 and eagle9, claiming the 21 chunks of `jobs.txt`): every
   column of the five test snapshots -> `pred/*.npz`. H nw072100 481 on the full 720 x 720 x 635 grid, its tau500
   reference height from the 240 grid of the same snapshot (`TAU_SNAP`).
2. `to_h5.py ATOM NAME...`: populations on the native Multi3D heights (fraction times the Multi3D total of the six
   levels), delta -> `delta_<ATOM>_<name>.json`, and the population file of Forward.jl ml mode.
3. `forward_hyades.sh` (from eagle7): Forward.jl ml mode for all ten atom/snapshot pairs and bifrost mode on
   en024048_hion_385 for both atoms, by ssh on idle hyades nodes, then `table2.py`. It sets `FFNOML_DATA_DIR`
   (`data/`); without it Forward.jl does not find the atmospheres, and in bifrost mode only prints "Skipping".
   `forward.sh` is the same on eagle7 alone, with step 2 first; `after_predict.sh` waits for step 1 and runs `forward.sh`.
4. `table2.py` -> `table2.log`, `table2_gnn.tex`: line-core NMAE in % of I_wing (core index 50; I_wing the mean Multi3D
   intensity at +818 km/s for H-alpha, +1627 km/s for Ca II 8542), against `data/ffnoml/reference/multi3d_synthesis`.
5. `refcheck.py`: the bifrost-mode check against the paper's Multi3D reference intensities, as line-core NMAE
   (0.019 % H, 0.033 % Ca II of I_wing).

The outputs are in `models/gnn_ffnoml_6x6/pipeline_predictions`, linked from R.
