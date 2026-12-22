#!/bin/bash
# H-alpha and Ca II 8542 from the GNN 6x6 continuation populations (to_h5.py) of the paper's five test snapshots, with
# FFNOML/Forward.jl in ml mode as the paper (zaug_paper_figs/forward_zaug.sh, gnn_ffnoml_6x6_forward_CA_20261217); nw072100
# H-alpha on the full 720 x 720 x 635 grid (s481full), as Table 2. Bifrost mode on en024048_hion_385 for both atoms checks
# that the present Forward.jl reproduces the Multi3D reference of the paper (ffnoml/reference/multi3d_synthesis). Run on eagle7.
set -u
B=/mn/stornext/d9/data/harshm
R=$B/data/ffnoml/analysis/gnn_ffnoml_6x6_table2_cont_off30_20261222
P=/astro/local/anaconda3/bin/python
export JULIA_DEPOT_PATH=$B/.julia_tmp JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-10} FFNOML_RUN_DIR=$R
julia=${FFNO_JULIA:-/tmp/julia-1.12.3/bin/julia}   # a local copy: from the network disk julia can fail to map its libraries
mkdir -p $R/IO $R/logs $R/training_FFNO3D_zscale_expand_lognlte
cd $R
if [ -z "${SKIP_TO_H5:-}" ]; then
  $P -u $R/to_h5.py CA en024048_hion_385 nw012023_1050 ch024031_by200bz005_450 cbh24_s0957 nw072100_s481 > $R/logs/to_h5_CA.log 2>&1 &
  $P -u $R/to_h5.py H en024048_hion_385 nw012023_1050 ch024031_by200bz005_450 cbh24_s0957 > $R/logs/to_h5_H.log 2>&1 &
  $P -u $R/to_h5.py H nw072100_s481full > $R/logs/to_h5_H_full.log 2>&1 &
  wait
  grep -q nw072100_s481 $R/logs/to_h5_CA.log && grep -q cbh24 $R/logs/to_h5_H.log && grep -q s481full $R/logs/to_h5_H_full.log || exit 1
fi
run() {  # run ATOM MODE NAME
    for try in 1 2 3; do
        FFNOML_ACTIVE_ATOMS=$1 FFNOML_FORWARD_MODE=$2 $julia --startup-file=no $B/FFNOML/Forward.jl --predname $3 && break
        echo "FAILED try $try"; sleep 20
    done > $R/logs/forward_$1_$2_$3.log 2>&1
}
for a in H CA; do run $a bifrost en024048_hion_385 & done
for n in en024048_hion_385 nw012023_1050 ch024031_by200bz005_450 cbh24_s0957; do run H ml $n & run CA ml $n & done
run CA ml nw072100_s481 &
wait
run H ml nw072100_s481full
echo ALLDONE > $R/forward.done
