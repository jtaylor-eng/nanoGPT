#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=sm3_e003_ood
#SBATCH --partition=nextgen
#SBATCH --exclude=a0339
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:30:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/smollm3_results/logs/%x_%j.log
set -euo pipefail
export SCRATCH=/fs/scratch/PAS2836/${USER:-$(whoami)}
export REPO="${REPO:-$SCRATCH/wt/nanogpt/smollm3-stieltjes}"
bash "$REPO/osc/run_smollm3_e003.sh" baseline_ood
