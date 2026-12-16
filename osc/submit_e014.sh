#!/usr/bin/env bash
# submit_e014.sh -> e014: 2-run 350M follow-up (user decision 2026-12-12 option d) under exact e012 protocol
# (fineweb25B 2.5B tok = 1 epoch, RNG-restore train.py, hardened 2.24x Triton Stieltjes kernel, seed 1337,
#  results under $LM_RESULTS/350m_fw25_rng/<row>/lr<lr>):
#   0: aswstieltjes_q3_d2_zi_xs  lr 6e-4  (Priority 1; e013 probe 30.1k tok/s = 23.05 h train -> 7 segs)
#   1: wstieltjes_q3_d2_xs       lr 3e-4  (Priority 2; e011 22.69 h / e012 6e-4 20.55 h total -> 7 segs)
# One chain of 7 segment arrays (4:15, WALL_LIMIT_S=13800, afterany); est ~42.5-45.5 GPU-h total
# (remaining budget 45.89 GPU-h; check seg 1-2 measured iters/seg to confirm combined fit, prioritizing task 0).
set -euo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/osc/env.sh"
cd "$REPO"; [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "dirty tree"; exit 1; }
TAG=350m_fw25_rng
mkdir -p "$LM_RESULTS/slurm" "$LM_RESULTS/$TAG"; cd "$LM_RESULTS/slurm"
M=$LM_RESULTS/$TAG/manifest_e014.txt; : > "$M"
C="CONFIG=lm_stieltjes_350m.py RESULTS_TAG=$TAG"
echo "$C aswstieltjes_q3_d2_zi_xs 6e-4" >> "$M"
echo "$C wstieltjes_q3_d2_xs 3e-4" >> "$M"
NSEG=(7 7)
EXP="ALL,REPO=$REPO,MANIFEST=$M,DATA_SRC=$SCRATCH/nanogpt_data/fineweb25B,MIN_TRAIN_TOKENS=2490000000,WALL_LIMIT_S=13800,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
dep=""; ids=""
for s in $(seq 1 7); do
  arr=$(for i in ${!NSEG[@]}; do [ ${NSEG[$i]} -ge $s ] && echo $i; done | paste -sd,)
  j=$(sbatch --parsable --job-name=lm_e014 --time=4:15:00 --exclude=a0339 --array=$arr --export=$EXP $dep "$REPO/osc/lm_array.sbatch")
  dep="--dependency=afterany:$j"; ids="$ids $j"
done
echo "e014 arrays:$ids  manifest $M  commit $(git -C "$REPO" rev-parse --short HEAD)" | tee "$LM_RESULTS/$TAG/jobs_e014.txt"
