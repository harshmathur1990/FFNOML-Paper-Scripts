# Source before running anything here: these scripts use the FFNOML code (its Python modules, FFNOInversion.jl, inputs/).
# FFNOML_DIR defaults to an FFNOML checkout next to this repository.
here=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
export FFNOML_DIR=${FFNOML_DIR:-$(dirname "$here")/FFNOML}
export PYTHONPATH="$FFNOML_DIR${PYTHONPATH:+:$PYTHONPATH}"
# the source data (FFNOML's DATA_DIR): bifrost_data/<simulation>/<snapshot>/ below it
export FFNOML_DATA_DIR=${FFNOML_DATA_DIR:-/mn/stornext/d9/data/harshm/data/}
