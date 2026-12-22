#!/bin/bash
# build_all.sh: the 12 snapshots (zaug training + validation split) with make_snapshot.py, in parallel, logs in logs/
A=/mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_20261216
source ~/loadnvidia.sh >/dev/null 2>&1
export PYTHONPATH=/mn/stornext/d9/data/harshm/data/ffnoml/models/gnn_vicentearevalo_385/pylib:/mn/stornext/d9/data/harshm/code_experiments/graphnet_nlte
export OMP_NUM_THREADS=2 MPLBACKEND=Agg
mkdir -p $A/data $A/logs
for s in ch012006:836 ch012012_hion:910 en024048_hion:465 nw012023:915 qs006003_sap:689 cbh24:s0910 \
         ch012006:849 ch012012_hion:984 en024048_hion:700 nw012023:940 qs006003_sap:900 cbh24:s0928; do
  IFS=: read sim snap <<< "$s"
  ( ~/nvidiaenv/bin/python -u $A/make_snapshot.py $sim $snap $A/data/${sim}_${snap} > $A/logs/${sim}_${snap}.log 2>&1 \
      && echo "DONE $sim $snap" || echo "FAIL $sim $snap" ) &
done
wait
