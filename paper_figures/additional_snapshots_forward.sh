#!/bin/bash
# H-alpha of nw072100 695 and sw072050 70 for the appendix, with Forward.jl on the 101-point grid of the main-text
# references (to +-818 km/s): bifrost mode on Viggo Hansteen's converged Multi3D H I populations (inputs from
# make_additional_snapshot_inputs.py), writing IO/intensity_bifrost_<name>_H.h5 in $R, and ML mode on the FFNO populations
# at the same columns and heights (make_additional_snapshot_ffno_pops.py), writing
# training_FFNO3D_zscale_expand_lognlte/intensity_ml_<name>_FFNO3D_H.h5. Run on a hyades host.
set -u
B=/mn/stornext/d9/data/harshm
R=$B/data/ffnoml/analysis/additional_snapshots
mkdir -p $R/IO
export JULIA_DEPOT_PATH=$B/.julia_tmp JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-64} FFNOML_ACTIVE_ATOMS=H FFNOML_RUN_DIR=$R
julia=${FFNO_JULIA:-/tmp/julia-1.12.3/bin/julia}
cd $R
for job in bifrost:nw072100_695m3d bifrost:sw072050_70m3d ml:nw072100_695m3d ml:sw072050_70m3dsub3; do
    mode=${job%%:*}; n=${job##*:}
    ( for try in 1 2 3 4 5; do
        FFNOML_FORWARD_MODE=$mode $julia --startup-file=no $B/FFNOML/Forward.jl --predname $n && break
        echo "FAILED try $try"; sleep 20; done ) > $R/forward_${mode}_$n.log 2>&1 &
done
wait
echo ALLDONE > $R/done
