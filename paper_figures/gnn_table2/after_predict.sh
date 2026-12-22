#!/bin/bash
# after_predict.sh: waits until every chunk of jobs.txt has its prediction (pred/*.npz) and no lane runs, then forward.sh and
# table2.py (on eagle7). A failed chunk (FAIL in a lane log) stops it.
R=/mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_table2_cont_off30_20261222
n=$(wc -l < $R/jobs.txt)
until [ $(ls $R/pred/*.npz 2>/dev/null | wc -l) -ge $n ] && [ $(grep -h -c DONE $R/lane_eagle*.log | paste -sd+ | bc) -ge $n ]; do
  grep -q FAIL $R/lane_eagle*.log && { echo "a chunk failed: $(grep -h FAIL $R/lane_eagle*.log)"; exit 1; }
  sleep 60
done
echo "predictions done $(date +%T)"
$R/forward.sh || { echo "forward.sh failed $(date +%T)"; exit 1; }
echo "forward done $(date +%T)"
/astro/local/anaconda3/bin/python -u $R/table2.py && echo "table2 done $(date +%T)"
