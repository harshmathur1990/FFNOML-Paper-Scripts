#!/bin/bash
# lane.sh GPU: takes the next unclaimed chunk of jobs.txt (ATOM SIM SNAP TAU_SNAP COLUMNS) and runs predict.py with the
# continuation checkpoint v3_lte_cont_off30/best.pth of the atom on it, until none is left (one GPU per lane, eagle7 or eagle9).
M=/mn/stornext/d9/data/harshm/data/ffnoml/models/gnn_ffnoml_6x6
R=/mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_table2_cont_off30_20261222
# eagle7 (T4, CUDA): loadnvidia.sh + nvidiaenv; eagle9 (MI100, ROCm): loadamd.sh + amdenv
case $(hostname) in
  eagle9*) source ~/loadamd.sh >/dev/null 2>&1; PY=~/amdenv/bin/python3 ;;
  *) source ~/loadnvidia.sh >/dev/null 2>&1; PY=~/nvidiaenv/bin/python ;;
esac
export PYTHONPATH=$M/../gnn_vicentearevalo_385/pylib:$M/code MPLBACKEND=Agg OMP_NUM_THREADS=8
gpu=$1; mkdir -p $R/claim $R/pred $R/logs
while read atom sim snap tau cols; do
  id=${atom}_${sim}_${snap}_${cols/:/-}
  mkdir $R/claim/$id 2>/dev/null || continue
  TAU_SNAP=$tau COLUMNS=$cols $PY -u $R/predict.py $M/$atom/v3_lte_cont_off30/best.pth $atom $sim $snap $R/pred/$id.npz cuda:$gpu \
    > $R/logs/predict_$id.log 2>&1 && echo "DONE $id $(hostname -s) gpu $gpu $(date +%T)" || echo "FAIL $id $(hostname -s) gpu $gpu $(date +%T)"
done < $R/jobs.txt
