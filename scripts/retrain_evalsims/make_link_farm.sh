#!/bin/bash
# The data root of the zaug_evalsims / zaug_ca_evalsims experiments (scripts/learning_curve.ini): DATA/bifrost_data/<sim>/<snap>
# with atm3d, mesh and H or CA (a Multi3D run directory), all links, nothing copied. zaug's snapshots link to
# bifrost_data; the new ones to Tiago's and Viggo's runs, with the atmosphere each Multi3D run solved
# (verify_inputs.py compares it with the run's out_atm).
# usage: make_link_farm.sh DATA   (e.g. data/ffnoml/analysis/retrain_evalsims_20261223/data)
set -euo pipefail
D=$1/bifrost_data
B=/mn/stornext/d9/data/harshm/data/bifrost_data
T=/mn/stornext/u3/tiago/data
V=/mn/stornext/d19/RoCS/viggoh/3d
mkdir -p $D/cbh24/s0955_half $D/cbh24/s0959_half $D/nw072100 $D/nw072100_alt/560 $D/nw072100_alt/700 $D/sw072050/70
for s in en024048_hion nw012023 ch012012_hion ch012006 qs006003_sap; do ln -sfn $B/$s $D/$s; done
for s in s0910 s0928; do ln -sfn $B/cbh24/$s $D/cbh24/$s; done
# Tiago's s0955_half run solved the cut60_150zinc atmosphere (550 heights, multi3d.input atmosid)
ln -sfn $T/cbh24/atm3d.cbh24_s0955_half_cut60_150zinc $D/cbh24/s0955_half/atm3d
ln -sfn $T/cbh24/mesh.cbh24_s0955_half_cut60_150zinc $D/cbh24/s0955_half/mesh
ln -sfn $T/rhout/cbh24/halpha/s0955_half/output $D/cbh24/s0955_half/H
# s0959_half has no mesh of its own; every 460-height half-resolution mesh of cbh24 is the same file (md5 516fe4d0...)
ln -sfn $T/cbh24/atm3d.cbh24_s0959_half $D/cbh24/s0959_half/atm3d
ln -sfn $T/cbh24/mesh.cbh24_s0928_half $D/cbh24/s0959_half/mesh
ln -sfn $T/rhout/cbh24/halpha/s0959_half/output $D/cbh24/s0959_half/H
# Viggo's nw072100_alt runs (360 x 360 x 868) read atm3d.nw072100_<snap>; their mesh is that of 695m3d
# (paper_figures/make_additional_snapshot_inputs.py: every second column, the same 868 heights)
for s in 560 700; do
    ln -sfn $V/nw072100_alt/atm3d.nw072100_$s $D/nw072100_alt/$s/atm3d
    ln -sfn $B/nw072100/695m3d/mesh $D/nw072100_alt/$s/mesh
    ln -sfn $V/nw072100_alt/thick/h/$s $D/nw072100_alt/$s/H
done
# sw072050 70: the 70m3d atmosphere (Viggo's columns and heights, make_additional_snapshot_inputs.py) and his H run
ln -sfn $B/sw072050/70m3d/atm3d $D/sw072050/70/atm3d
ln -sfn $B/sw072050/70m3d/mesh $D/sw072050/70/mesh
ln -sfn $V/sw072050/thick/h/070 $D/sw072050/70/H
# Ca II: the paper's Betzy subgrid runs
for s in s481 695sub3; do ln -sfn $B/nw072100/$s $D/nw072100/$s; done
ln -sfn $B/sw072050/70sub5 $D/sw072050/70sub5
