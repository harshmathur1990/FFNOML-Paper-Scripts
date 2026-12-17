#!/bin/bash
# Olivia (sigma2, project nn2834k) for FFNOML's submit_slurm.sh and run_slurm_inversion.sbatch: the settings that were in
# run_olivia_inversion.sbatch, run_olivia_login_preflight.sh and examples/inversion_run/olivia_runtime_environment.sh.
#   repo=/cluster/projects/nn2834k/harshm/FFNOML
#   FFNO_SITE_ENV=/cluster/projects/nn2834k/harshm/FFNOML-Paper-Scripts/ffnoml_site/olivia_site.sh \
#   FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/inversion.toml" \
#     bash "$repo/FFNOInversion.jl/scripts/submit_slurm.sh" [--time=... --nodes=... ...]

# the former #SBATCH defaults: accel partition, 8 nodes x 4 GPUs, two Julia ranks of 128 threads per node, 24 h
FFNO_SBATCH_ARGS="--account=nn2834k --partition=accel --network=job_vni --mem-per-gpu=40G --nodes=8 --ntasks=16 \
--ntasks-per-node=2 --gpus-per-node=4 --cpus-per-task=128 --time=1-00:00:00"
export FFNO_CPUS_PER_NODE=288                         # an accel node

if [[ "${FFNO_SITE_CONTEXT:-job}" == login ]]; then
    # x86-64 login nodes: their own Julia and a login-only depot (the home directory has no storage)
    module --quiet reset
    module load NRIS/Login
    module load Julia/1.12.2
    export FFNO_PREFLIGHT_JULIA_DEPOT=/cluster/projects/nn2834k/harshm/julia-depot-login
else
    # neoverse_v2 accelerator nodes
    module --quiet reset
    source /cluster/home/harshm/loadnvidiampi.sh
    export FFNO_JULIA=/cluster/software/NRIS/neoverse_v2/software/Julia/1.12.2/bin/julia
    export FFNO_FSDP_PYTHON=/cluster/projects/nn2834k/harshm/nvidiaenv/bin/python3
    export FFNO_CXX=c++
    export FFNO_JULIA_DEPOT=/cluster/projects/nn2834k/harshm/julia-depot-prod
    export FFNO_MUSPEL_DIR=/cluster/projects/nn2834k/harshm/julia-sources/Muspel.jl

    # MPI over Slingshot (cxi), as validated with the nested NCCL service
    export FFNO_SRUN_ARGS="--mpi=pmix"
    export FFNO_MPI_ABI=OpenMPI
    export FFNO_FSDP_SRUN_ARGS="--network=no_vni"
    export HSA_FORCE_FINE_GRAIN_PCIE=${HSA_FORCE_FINE_GRAIN_PCIE:-1}
    export FI_MR_CACHE_MONITOR=${FI_MR_CACHE_MONITOR:-userfaultfd}
    export FI_CXI_DISABLE_HOST_REGISTER=${FI_CXI_DISABLE_HOST_REGISTER:-1}
    export FI_CXI_DEFAULT_CQ_SIZE=${FI_CXI_DEFAULT_CQ_SIZE:-131072}
    export FI_CXI_RDZV_PROTO=${FI_CXI_RDZV_PROTO:-alt_read}
    export FI_CXI_RDZV_EAGER_SIZE=${FI_CXI_RDZV_EAGER_SIZE:-0}
    export FI_CXI_RDZV_THRESHOLD=${FI_CXI_RDZV_THRESHOLD:-0}
    export FI_CXI_RDZV_GET_MIN=${FI_CXI_RDZV_GET_MIN:-0}
    export FI_CXI_DEFAULT_TX_SIZE=${FI_CXI_DEFAULT_TX_SIZE:-2048}
    export NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-1}
    export NCCL_NET_GDR_LEVEL=${NCCL_NET_GDR_LEVEL:-PHB}
    export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-hsn0,hsn1,hsn2,hsn3}
    export FI_CXI_RX_MATCH_MODE=${FI_CXI_RX_MATCH_MODE:-hybrid}
    export NCCL_PROTO=${NCCL_PROTO:-^LL128}
    export FI_PROVIDER=${FI_PROVIDER:-cxi}
    export OMPI_MCA_pml=${OMPI_MCA_pml:-cm}
    export OMPI_MCA_mtl=${OMPI_MCA_mtl:-ofi}
    export OMPI_MCA_mtl_ofi_av=${OMPI_MCA_mtl_ofi_av:-table}
fi
