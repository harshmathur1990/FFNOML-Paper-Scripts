#!/bin/bash
# push_olivia.sh (on hyades1, through the ssh master ~/.ssh/olivia): the training files of the 12 snapshots to
# /cluster/work/projects/nn2834k/harshm/input/gnn_ffnoml_6x6 (not press.dat, lte_*.dat: unused by the 6-input training)
A=/mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_20261216
O=harshm@olivia.sigma2.no; S="ssh -o BatchMode=yes -o ControlPath=$HOME/.ssh/olivia"
$S $O mkdir -p /cluster/work/projects/nn2834k/harshm/input/gnn_ffnoml_6x6 && \
rsync -a --partial -e "$S" --include='*/' --include='temp.dat' --include='veloc.dat' --include='ne.dat' --include='mass.dat' \
  --include='pops_H.dat' --include='pops_CA.dat' --include='grid.npz' --include='MANIFEST.json' --exclude='*' \
  $A/data/ $O:/cluster/work/projects/nn2834k/harshm/input/gnn_ffnoml_6x6/ && echo PUSH_DONE || echo PUSH_FAIL
