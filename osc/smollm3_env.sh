# Shared OSC paths for the SmolLM3-3B-Base Stieltjes direction. `source osc/smollm3_env.sh`
export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/${USER:-$(whoami)}}
export REPO=${REPO:-$SCRATCH/wt/nanogpt/smollm3-stieltjes}
export VENV=${VENV:-$SCRATCH/venvs/smollm3}
export DATA_DIR=${DATA_DIR:-$SCRATCH/smollm3_data}
export RES_DIR=${RES_DIR:-$SCRATCH/smollm3_results}
export MODEL_ID=${MODEL_ID:-HuggingFaceTB/SmolLM3-3B-Base}
export HF_HOME=${HF_HOME:-$SCRATCH/hf}
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SCRATCH/.triton-cache}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$SCRATCH/.inductor-cache}
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
