#!/usr/bin/env bash
# Submit batched post-train evaluations (Downstream LAMBADA/HellaSwag + Official RULER S-NIAH-1/2,
# and/or Long-Context ArXiv/PG-19 32k..128k PPL) for completed 350M 1-Chinchilla checkpoints.
#
# Required env:
#   REPO          immutable per-SHA checkout path
#   RUNS          space-separated list of <row>/<lr_dir> entries (e.g. "softmax_xs_qkn/lr1.2e-3 ...")
# Optional env:
#   BATCH_NAME    manifest/job suffix (default: b1)
#   MODES         space-separated subset of "dr long" (default: "dr long")
#   TAG           results tag under $LM_RESULTS (default: 350m_dclm_chinchilla)
#   DR_TIME       walltime for dr array (default: 1:45:00)
#   LONG_TIME     walltime for long array (default: 3:30:00)
#   SUITES        colon-separated long-eval suites (default: arxiv_64k:pg19_64k:pg19_128k:arxiv_128k; commas are auto-converted to colons for Slurm --export safety)
#   DRY_RUN       1 to print sbatch commands without submitting
set -euo pipefail

export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
export REPO=${REPO:?REPO must be set}
source "$REPO/osc/env.sh"

cd "$REPO"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "ERROR: dirty tree in $REPO" >&2; exit 1; }
SHA=$(git rev-parse --short HEAD)

TAG=${TAG:-350m_dclm_chinchilla}
BATCH_NAME=${BATCH_NAME:-b1}
MODES=${MODES:-dr long}
DR_PARTITION=${DR_PARTITION:-nextgen}
DR_TIME=${DR_TIME:-1:45:00}
LONG_TIME=${LONG_TIME:-3:30:00}
SUITES=${SUITES:-arxiv_64k:pg19_64k:pg19_128k:arxiv_128k}
SUITES_SAFE=${SUITES//,/:}
DRY_RUN=${DRY_RUN:-0}
RUNS=${RUNS:?RUNS must be set (space-separated <row>/<lr_dir>)}

SLURM_DIR=$LM_RESULTS/$TAG/slurm
mkdir -p "$SLURM_DIR"
cd "$SLURM_DIR"

RUNS_FILE=$SLURM_DIR/eval_runs_${BATCH_NAME}.txt
: > "$RUNS_FILE"
read -r -a RUN_LIST <<< "$RUNS"
for r in "${RUN_LIST[@]}"; do
  D="$LM_RESULTS/$TAG/$r"
  [ -f "$D/TRAIN_DONE" ] || { echo "ERROR: missing TRAIN_DONE at $D" >&2; exit 2; }
  [ -f "$D/ckpt.pt" ] || { echo "ERROR: missing ckpt.pt at $D" >&2; exit 3; }
  echo "$r" >> "$RUNS_FILE"
done

N_TASKS=$(( ${#RUN_LIST[@]} - 1 ))
echo "=== lm350m-chinchilla-dclm eval submit commit=$SHA tag=$TAG batch=$BATCH_NAME n_runs=${#RUN_LIST[@]} modes='$MODES' ==="
echo "runs_file: $RUNS_FILE"

for mode in $MODES; do
  case "$mode" in
    dr)
      [ -s "$SCRATCH/nanogpt_data/ruler/PaulGrahamEssays.json" ] || { echo "ERROR: missing PaulGrahamEssays.json" >&2; exit 4; }
      cmd=(sbatch --parsable
        --job-name="chin_eval_dr_${BATCH_NAME}"
        --partition="$DR_PARTITION"
        --time="$DR_TIME"
        --exclude=a0339
        --output="$SLURM_DIR/%x_%A_%a.log"
        --array="0-$N_TASKS"
        --export="ALL,REPO=$REPO,TAG=$TAG,RUNS_FILE=$RUNS_FILE"
        "$REPO/osc/eval_chinchilla_dr.sbatch")
      ;;
    long)
      for b in arxiv_64k.bin pg19_64k.bin pg19_128k.bin arxiv_128k.bin; do
        [ -f "$SCRATCH/nanogpt_data/long_eval/$b" ] || { echo "ERROR: missing long_eval/$b" >&2; exit 5; }
      done
      cmd=(sbatch --parsable
        --job-name="chin_eval_long_${BATCH_NAME}"
        --time="$LONG_TIME"
        --exclude=a0339
        --output="$SLURM_DIR/%x_%A_%a.log"
        --array="0-$N_TASKS"
        --export="ALL,REPO=$REPO,TAG=$TAG,RUNS_FILE=$RUNS_FILE,SUITES=$SUITES_SAFE"
        "$REPO/osc/eval_chinchilla_long.sbatch")
      ;;
    *)
      echo "ERROR: unknown mode '$mode'" >&2
      exit 6
      ;;
  esac
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN [$mode]: ${cmd[*]}"
  else
    jid=$("${cmd[@]}")
    echo "SUBMITTED [$mode]: $jid"
  fi
done
