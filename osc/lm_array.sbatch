#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=lm1012
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:30:00
#SBATCH --output=%x_%A_%a.log
# array over lines of $MANIFEST: "[VAR=value ...] <row> <lr> [seed]"
export SCRATCH=/fs/scratch/PAS2836/$USER
[ -n "${DATA_SRC_OVERRIDE:-}" ] && export DATA_SRC=$DATA_SRC_OVERRIDE   # backward compat; env.sh keeps DATA_SRC
source ${REPO:-$SCRATCH/nanoGPT}/osc/env.sh
set -- $(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $MANIFEST)
while [[ ${1:-} == *=* ]]; do export "$1"; shift; done
bash $REPO/osc/run_lm.sh "$@"
