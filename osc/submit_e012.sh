#!/usr/bin/env bash
# submit_e012.sh -> e012: 5-run 350M grid on fineweb25B (2.5B tok = 1 epoch, RNG-restore train.py,
# hardened 2.24x Triton Stieltjes kernel, seed 1337, results under $LM_RESULTS/350m_fw25_rng/<row>/lr<lr>).
#   0: softmax_xs           lr 6e-4   (e011: 21.80 h train -> 7 segs)
#   1: softmax_xs           lr 1.2e-3 (e011: 21.80 h train -> 7 segs)
#   2: wstieltjes_q3_d2_xs  lr 6e-4   (e011: 22.69 h train -> 8 segs)
#   3: wstieltjes_q3_d2_xs  lr 1.2e-3 (e011: 22.69 h train -> 8 segs)
#   4: asentmax_zi_xs       lr 6e-4   (e011: 33.61 h train -> 11 segs; 1.2e-3 diverged twice at 350M)
# One chain of 11 segment arrays (4:15, WALL_LIMIT_S=13800, afterany); est 122.6 train / ~127.5 total GPU-h.
set -euo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/osc/env.sh"
cd "$REPO"; [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "dirty tree"; exit 1; }
TAG=350m_fw25_rng
mkdir -p "$LM_RESULTS/slurm" "$LM_RESULTS/$TAG"; cd "$LM_RESULTS/slurm"
M=$LM_RESULTS/$TAG/manifest_e012.txt; : > "$M"
C="CONFIG=lm_stieltjes_350m.py RESULTS_TAG=$TAG"
for lr in 6e-4 1.2e-3; do echo "$C softmax_xs $lr" >> "$M"; done
for lr in 6e-4 1.2e-3; do echo "$C wstieltjes_q3_d2_xs $lr" >> "$M"; done
echo "$C asentmax_zi_xs 6e-4" >> "$M"
NSEG=(7 7 8 8 11)
EXP="ALL,REPO=$REPO,MANIFEST=$M,DATA_SRC=$SCRATCH/nanogpt_data/fineweb25B,MIN_TRAIN_TOKENS=2490000000,WALL_LIMIT_S=13800,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
dep=""; ids=""
for s in $(seq 1 11); do
  arr=$(for i in ${!NSEG[@]}; do [ ${NSEG[$i]} -ge $s ] && echo $i; done | paste -sd,)
  j=$(sbatch --parsable --job-name=lm_e012 --time=4:15:00 --exclude=a0339 --array=$arr --export=$EXP $dep "$REPO/osc/lm_array.sbatch")
  dep="--dependency=afterany:$j"; ids="$ids $j"
done
echo "e012 arrays:$ids  manifest $M  commit $(git -C "$REPO" rev-parse --short HEAD)" | tee "$LM_RESULTS/$TAG/jobs_e012.txt"
