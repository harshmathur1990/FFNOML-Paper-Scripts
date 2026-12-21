#!/bin/bash
# Phase 7 step 3 given-population run on one hyades node: bash run.sh [config] (default forward.toml). All populations are given,
# so no FFNO service starts. FFNO_H_ATOM / FFNO_CA_ATOM choose other atom files in inputs/atoms.
source ~/loadgcc.sh >/dev/null 2>&1 || true
set -o errexit -o nounset -o pipefail
export CXX=g++ CC=gcc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=/mn/stornext/d9/data/harshm/code_experiments/ffnoml-stokes
JULIA=${JULIA:-/tmp/julia-1.12.6/bin/julia}
THREADS=${THREADS:-16}
CONFIG=${1:-forward.toml}
export FFNOML_RUN_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export FFNO_THREADS_PER_RANK=${THREADS}
cd "${FFNOML_RUN_DIR}"
mkdir -p outputs
package=${REPO}/FFNOInversion.jl
library=inputs/wittmann/libwitt_ffno.so
[[ -f "${library}" ]] || "${JULIA}" --project="${package}" --startup-file=no "${package}/scripts/build_wittmann_backend.jl" "${library}"
# source revision: recorded from the checkout host (the worktree .git points to another mount)
"${JULIA}" --project="${package}" --startup-file=no --threads="${THREADS}" "${package}/scripts/invert.jl" "${CONFIG}" model_factory.jl
