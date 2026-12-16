#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=de_niah
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --array=0-3
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/nanogpt_results/logs/%x_%A_%a.log
# direction downstream-eval: single-needle retrieval (eval_niah.py) on one 125M checkpoint per array task
# -> $LM_RESULTS/$TAG/<run>/$OUT_NAME. TAG= results tag (default 125m_fw25_rng); RUNS_FILE= file of <row>/<lr dir>
# lines (relative to $DE_REPO; default: the 4 clean lr1.2e-3 seed-1337 rows). EXTRA= passes extra eval_niah.py args.
set -uo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
DE_REPO=${REPO:-$SCRATCH/wt/nanogpt/downstream-eval}
source $DE_REPO/osc/env.sh
REPO=$DE_REPO VENV=$SCRATCH/venvs/nanogpt-eval
export TIKTOKEN_CACHE_DIR=$SCRATCH/.tiktoken-cache
source $VENV/bin/activate
TAG=${TAG:-125m_fw25_rng}
if [ -n "${RUNS_FILE:-}" ]; then
  mapfile -t RUNS < <(grep -vE '^\s*(#|$)' $DE_REPO/$RUNS_FILE)
else
  RUNS=(softmax_xs/lr1.2e-3 asentmax_zi_xs/lr1.2e-3 wstieltjes_q3_d2_xs/lr1.2e-3 aswstieltjes_q3_d2_zi_xs/lr1.2e-3)
fi
[ -n "${RUNS[$SLURM_ARRAY_TASK_ID]:-}" ] || { echo "no run for task $SLURM_ARRAY_TASK_ID (${#RUNS[@]} runs)"; exit 1; }
D=$LM_RESULTS/$TAG/${RUNS[$SLURM_ARRAY_TASK_ID]}
OUT_NAME=${OUT_NAME:-niah_v2.json}
PG19=$SCRATCH/nanoGPT/data/pg19_long/pg19_long.bin
[ -z "$(git -C $REPO status --porcelain)" ] || { echo "dirty tree $REPO"; exit 1; }
echo "commit $(git -C $REPO rev-parse --short HEAD) $(nvidia-smi --query-gpu=name --format=csv,noheader) run $D"
[ -f $D/TRAIN_DONE ] || { echo "no TRAIN_DONE in $D"; exit 1; }
[ -f $D/$OUT_NAME ] && { echo "exists $D/$OUT_NAME"; exit 0; }
cd $TMPDIR
python $REPO/eval_niah.py --out_dir=$D --data_file=$PG19 --out_name=$OUT_NAME ${EXTRA:-} || exit 1
echo DONE $(date '+%H:%M:%S')
