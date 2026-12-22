#!/bin/bash
# forward_hyades.sh: the Forward.jl runs of forward.sh (after its to_h5.py step), spread over idle hyades nodes by ssh
# instead of all on eagle7, then table2.py. Each line of the plan: HOST THREADS ATOM MODE NAME. Run on eagle7 with nohup.
set -u
B=/mn/stornext/d9/data/harshm   # source atmospheres and Multi3D populations: $B/data/bifrost_data
R=$B/data/ffnoml/analysis/gnn_ffnoml_6x6_table2_cont_off30_20261222
plan="hyades3 64 H bifrost en024048_hion_385
hyades3 64 CA bifrost en024048_hion_385
hyades4 48 H ml en024048_hion_385
hyades4 48 CA ml en024048_hion_385
hyades4 48 H ml nw012023_1050
hyades4 48 CA ml nw012023_1050
hyades5 64 H ml ch024031_by200bz005_450
hyades5 64 CA ml ch024031_by200bz005_450
hyades19 32 H ml cbh24_s0957
hyades19 32 CA ml cbh24_s0957
hyades18 64 CA ml nw072100_s481
hyades17 64 H ml nw072100_s481full"
run() {  # run HOST THREADS ATOM MODE NAME
    for try in 1 2 3; do
        ssh -n -o BatchMode=yes $1 "cd $R && JULIA_DEPOT_PATH=$B/.julia_tmp JULIA_NUM_THREADS=$2 FFNOML_RUN_DIR=$R FFNOML_DATA_DIR=$B/data \
            FFNOML_ACTIVE_ATOMS=$3 FFNOML_FORWARD_MODE=$4 /tmp/julia-1.12.3/bin/julia --startup-file=no $B/FFNOML/Forward.jl --predname $5" && break
        echo "FAILED try $try"; sleep 20
    done > $R/logs/forward_$3_$4_$5.log 2>&1
    echo "$(date +%T) $1 $3 $4 $5 $(grep -q 'FAILED try 3' $R/logs/forward_$3_$4_$5.log && echo FAIL || echo done)"
}
echo "start $(date +%T)"
while read -r h t a m n; do run $h $t $a $m $n & sleep 2; done <<< "$plan"
wait
echo ALLDONE > $R/forward.done
echo "forward done $(date +%T)"
/astro/local/anaconda3/bin/python -u $R/table2.py && echo "table2 done $(date +%T)"
