#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=sm3_e006_tr
#SBATCH --partition=nextgen
#SBATCH --exclude=a0339
#SBATCH --array=0-1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:55:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/smollm3_results/logs/%x_%A_%a.log
set -euo pipefail
export SCRATCH=/fs/scratch/PAS2836/${USER:-$(whoami)}
export REPO="${REPO:-$SCRATCH/wt/nanogpt/smollm3-stieltjes}"
export WALL_LIMIT_S="${WALL_LIMIT_S:-12600}"
bash "$REPO/osc/run_smollm3_e006.sh" train_task "$SLURM_ARRAY_TASK_ID"
