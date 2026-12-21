#!/bin/bash
# Phase 7 step 3, run A, from the Mac or any host: bash run_ffno_full.sh. One Julia process on the first service host;
# the zaug FFNO service on the CPUs of six Zen 3 hyades nodes (8 ranks each, gloo over InfiniBand).
source ~/loadgcc.sh >/dev/null 2>&1 || true
set -o errexit -o nounset -o pipefail
export CXX=g++ CC=gcc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=/mn/stornext/d9/data/harshm/code_experiments/ffnoml-stokes
package=${REPO}/FFNOInversion.jl
JULIA=${JULIA:-/tmp/julia-1.12.6/bin/julia}
export FFNOML_RUN_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "${FFNOML_RUN_DIR}"
mkdir -p outputs/ffno_full/diagnostics
model_env=/mn/stornext/d9/data/harshm/data/ffnoml/models/zaug/H/experiment.env
export FFNO_FSDP_LAUNCHER=${package}/scripts/ffno_fsdp_service_cpu_hosts.sh
export FFNO_FSDP_CPU_HOSTS=${FFNO_FSDP_CPU_HOSTS:-hyades11,hyades13,hyades14,hyades16,hyades5,hyades8}
export FFNO_FSDP_NPROC_PER_NODE=8 FFNO_FSDP_IFACE=ibp65s0
export FFNO_FSDP_PYTHON=${HOME}/env/bin/python3.12
# every service host: the environment, and the zaug model's settings (output mode, architecture)
export FFNO_FSDP_REMOTE_SETUP="source ~/loadgcc.sh >/dev/null 2>&1; set -a; source <(grep -E '^FFNOML_(OUTPUT_MODE|LAM_TOTAL|MODEL_CONFIG)=' ${model_env}); set +a"
export FFNO_FSDP_SERVICE_HOST=${FFNO_FSDP_CPU_HOSTS%%,*} FFNO_FSDP_SERVICE_PORT=29971
export FFNO_GPU_CONTROL_HOST=127.0.0.1
export FFNO_GPU_DIAGNOSTICS_DIR=${FFNOML_RUN_DIR}/outputs/ffno_full/diagnostics
set -a; source <(grep -E '^FFNOML_(OUTPUT_MODE|LAM_TOTAL|MODEL_CONFIG)=' "${model_env}"); set +a
export FFNO_THREADS_PER_RANK=32
exec "${JULIA}" --project="${package}" --startup-file=no --threads=32 "${package}/scripts/invert.jl" forward_ffno_full.toml model_factory.jl
