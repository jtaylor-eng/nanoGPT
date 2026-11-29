"""Clean 125M true-window vs query-scaling plot on wstieltjes_q3_d2_xs.
Reads stats.npz from attn_stats_clean (a=0) plus any existing attn_stats_win_a* and attn_stats_sched_a*
subdirectories under <run dir>.

    python3 plot_win.py <run dir> <out png>
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

run, out = sys.argv[1], sys.argv[2]
base_dir = os.path.join(run, 'attn_stats_clean')
S0 = np.load(os.path.join(base_dir, 'stats.npz'))
nope = list(S0['nope'])
j_sup = list(S0['stats']).index('support')
nb = S0['loss_binned'].shape[1]
edges = np.unique(np.round(np.geomspace(1, nb, 40)).astype(int))
starts = np.r_[0, edges[:-1]]
x = 64 * np.sqrt(np.maximum(starts, 0.5) * edges)
lb = lambda v: np.stack([v[..., a:b].mean(-1) for a, b in zip(starts, edges)], -1)
base_loss = S0['loss_binned']

series = [('a = 0 (baseline)', base_dir, '#000000', '-')]
win_specs = [
    ('-0.1', '#7b3294'), ('-0.05', '#2ca02c'), ('0.05', '#1f77b4'), ('0.1', '#ff7f0e'), ('0.2', '#d62728'),
]
for a, col in win_specs:
    p = os.path.join(run, f'attn_stats_win_a{a}')
    if os.path.exists(os.path.join(p, 'stats.npz')):
        series.append((f'win d/s, a = {a}', p, col, '-'))
sched_specs = [('0.1', '#ff7f0e'), ('0.2', '#d62728')]
for a, col in sched_specs:
    p = os.path.join(run, f'attn_stats_sched_a{a}')
    if os.path.exists(os.path.join(p, 'stats.npz')):
        series.append((f'scale q*s, a = {a}', p, col, '--'))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
for label, p, col, ls in series:
    S = np.load(os.path.join(p, 'stats.npz'))
    sup = S['binned'][:, j_sup][:, :, nope].mean(axis=(1, 2))
    ax1.plot(x, lb(sup).mean(0), ls, color=col, label=label)
    d = lb(S['loss_binned'] - base_loss)
    m, se = d.mean(0), d.std(0, ddof=1) / np.sqrt(len(d))
    ax2.plot(x, m, ls, color=col, label=label)
    if ls == '-' and p != base_dir:
        ax2.fill_between(x, m - se, m + se, color=col, alpha=0.15, lw=0)

for ax in (ax1, ax2):
    ax.set_xscale('log')
    ax.axvline(2048, color='k', lw=0.6, ls=':')
    ax.grid(alpha=0.3, which='both', lw=0.5)
    ax.set_xlabel('query position')
    ax.legend(fontsize=8)
ax1.set_yscale('log')
ax1.set_ylabel('NoPE support (nonzero keys)')
ax2.set_ylabel('loss - loss(a = 0), nats (+-1 SE over 8 papers)')
fig.suptitle('wstieltjes_q3_d2_xs 125M clean (fw25, RNG-restored), lr 1.2e-3, ArXiv 16k: true window d(i) vs query scaling', fontsize=10)
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
fig.tight_layout()
fig.savefig(out, dpi=110)
plt.close(fig)
print('wrote', out)
