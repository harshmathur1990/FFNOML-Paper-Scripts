#!/bin/bash
# graphnet_nlte (branch ffnoml-multisnap, copied to code/) on the 6 + 6 snapshots of the FFNO (zaug) split, one atom per
# job, gnn_385's recipe (conf_<ATOM>.dat): ONE GH200, 48 h.  sbatch --job-name=gnn6x6_<ATOM> train_olivia.sbatch ATOM [seed] [conf]
# conf: the config prefix, conf (default) or conf_cont (100 more epochs from the first run, init_from)
#SBATCH --job-name=gnn6x6
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --account=nn2834k
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -o errexit -o nounset -o pipefail
atom=$1
module -q restore
source /cluster/home/harshm/loadnvidia.sh
run=/cluster/work/projects/nn2834k/harshm/outputs/gnn_ffnoml_6x6
export PYTHONPATH=/cluster/projects/nn2834k/harshm/gnn_pylib${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=4
mkdir -p $run/$atom
cd $run/code                     # gnn_train.py copies Dataset.py etc. from the current folder
echo "Job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, atom $atom, start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/cluster/projects/nn2834k/harshm/nvidiaenv/bin/python3 -u gnn_train.py $run/${3:-conf}_$atom.dat ${2:-777}
echo "end $(date)"
