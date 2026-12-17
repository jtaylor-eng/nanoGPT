# 350M (24L x 16H x 1024, 353.6M params), T=2048, DCLM-Edu 1-Chinchilla (7.078B tokens = 13,500 steps).
# NAPE exponential slopes on 8 of 16 heads (row_args also passes --nape_slope_type=exp).
# 524,288 tokens/step = batch_size(8) x gradient_accumulation_steps(32) x block_size(2048).
# 13,500 steps x 524,288 tok/step = 7,077,888,000 tokens (1.00x Chinchilla at 20 tok/param).
dataset = 'dclm_edu_8B'
n_layer = 24
n_head = 16
n_embd = 1024
block_size = 2048
bias = False
dropout = 0.0
pos_emb = 'nape'
nape_slope_type = 'exp'
batch_size = 8
gradient_accumulation_steps = 32
max_iters = 13500
lr_decay_iters = 13500
warmup_iters = 500
learning_rate = 1.2e-3       # overridden per job
min_lr = 1.2e-4              # overridden per job (= lr / 10)
beta1 = 0.9
beta2 = 0.95
weight_decay = 0.1
grad_clip = 1.0
eval_interval = 500
eval_iters = 24              # 24 x 8 x 2048 = 393,216 val tokens per periodic eval
final_eval_iters = 200       # 200 x 8 x 2048 = 3,276,800 val tokens for selection
log_interval = 10
always_save_checkpoint = True
compile = True
wandb_log = False
