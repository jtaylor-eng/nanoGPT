# 3B-scale (~3.10B total / 2.94B non-emb) NAPE Stieltjes LM config, T=2048, 1 Chinchilla (~60B tokens).
# head_dim = 3072 / 24 = 128 (power of 2 required by triton_stieltjes and AdaSplash).
# Global batch = 1,048,576 tokens/step (512 seqs x 2048); 1 Chinchilla = 60B tokens = 57,220 steps
# (= 2.40 epochs on fineweb25B; recommend >= 60B unique tokens of FineWeb or DCLM-Edu for 1.0 epoch).
# With 8x H100/A100-80GB DDP: torchrun --standalone --nproc_per_node=8 train.py config/lm_stieltjes_3b.py ...
# (gradient_accumulation_steps is automatically divided by WORLD_SIZE inside train.py).
dataset = 'fineweb25B'
n_layer = 26
n_head = 24
n_embd = 3072
block_size = 2048
bias = False
dropout = 0.0
pos_emb = 'nape'
nape_slope_type = 'exp'
batch_size = 4                     # per-GPU micro-batch; adjust for GPU VRAM
gradient_accumulation_steps = 128  # 128 * 4 * 2048 = 1,048,576 tokens/step (divided by WORLD_SIZE under DDP)
max_iters = 57220                  # 57,220 * 1,048,576 = 60.00B tokens (~1.0 Chinchilla for 3.0B)
lr_decay_iters = 57220
warmup_iters = 2000
learning_rate = 3e-4               # Chinchilla-scale 3B LR (with QK-Norm; sweep 3e-4 / 6e-4 if desired)
min_lr = 3e-5                      # learning_rate / 10
beta1 = 0.9
beta2 = 0.95
weight_decay = 0.1
grad_clip = 1.0
eval_interval = 500
eval_iters = 32
final_eval_iters = 200
log_interval = 10
always_save_checkpoint = True
compile = True
wandb_log = False
