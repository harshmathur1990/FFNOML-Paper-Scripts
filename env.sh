# Source before running anything here: these scripts use the FFNOML code (its Python modules, FFNOInversion.jl, inputs/).
# FFNOML_DIR defaults to an FFNOML checkout next to this repository.
here=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
export FFNOML_DIR=${FFNOML_DIR:-$(dirname "$here")/FFNOML}
export PYTHONPATH="$FFNOML_DIR${PYTHONPATH:+:$PYTHONPATH}"
