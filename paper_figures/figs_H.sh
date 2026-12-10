#!/bin/bash
# The paper's H I figures from the zaug model (models/zaug), whose populations and intensities the model directory of
# zaug_paper_figs links: mpp.py line-core maps (fig:linecore), zero_new.py finer grids (fig:zero), stats.py profile-error
# statistics (fig:lineerrorstat) and mean spectra of both lines (fig:meanspec), snm.py population metrics
# (fig:popmetrics), and nw072100_extended_full.py (fig:extended). Figures go to $R/figs (stats.py: $R/training_FFNO3D_zscale_expand_lognlte,
# nw072100: zaug_paper_compare/full/figs). PYTHON names an interpreter with numpy, h5py and matplotlib.
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
source "$dir/../env.sh"
R=/mn/stornext/d9/data/harshm/data/ffnoml/analysis/zaug_paper_figs
export FFNOML_RUN_DIR=$R OMP_NUM_THREADS=8 MPLBACKEND=Agg FFNOML_ACTIVE_ATOMS=H
export PYTHONPATH="$PYTHONPATH:$dir:$dir/.."
py=${PYTHON:-python}
cd "$dir"
$py -c "import mpp; mpp.make_line_core_intensity_compare_plots()" > $R/mpp_H.log 2>&1 || echo "FAILED mpp" &
$py zero_new.py > $R/zero.log 2>&1 || echo "FAILED zero" &
$py stats.py > $R/stats.log 2>&1 || echo "FAILED stats" &
$py nw072100_extended_full.py > $R/nw072100.log 2>&1 || echo "FAILED nw072100" &
$py snm.py --output-dir $R/figs --atoms H > $R/snm.log 2>&1 || echo "FAILED snm" &
wait
echo figs finished
