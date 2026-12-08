#!/bin/bash
# The paper's Ca II figures from the zaug Ca II model (models/zaug), whose populations and intensities the model
# directory of zaug_paper_figs links: mpp.py line-core maps (fig:calinecore), zero_new.py finer grids (fig:cazero), and
# snm.py population metrics (fig:capopmetrics). The mean spectra of both lines come from stats.py in figs_H.sh.
# PYTHON names an interpreter with numpy, h5py and matplotlib.
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
source "$dir/../env.sh"
R=/mn/stornext/d9/data/harshm/data/ffnoml/analysis/zaug_paper_figs
export FFNOML_RUN_DIR=$R OMP_NUM_THREADS=8 MPLBACKEND=Agg FFNOML_ACTIVE_ATOMS=CA
export PYTHONPATH="$PYTHONPATH:$dir:$dir/.."
py=${PYTHON:-python}
cd "$dir"
$py -c "import mpp; mpp.make_line_core_intensity_compare_plots()" > $R/mpp_CA.log 2>&1 || echo "FAILED mpp" &
$py zero_new.py > $R/zero_CA.log 2>&1 || echo "FAILED zero" &
$py snm.py --output-dir $R/figs --atoms CA > $R/snm_CA.log 2>&1 || echo "FAILED snm" &
wait
echo figs finished
