"""Figures for the Bon View paper. Usage: py -3.13 make_figures.py <run_dir> <fig_dir>"""
import sys, ast
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

RUN, FIG = sys.argv[1], sys.argv[2]
BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#b5b5b5'
INK, INK2 = '#191919', '#666666'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300})
NAMES = {'llama3.1:8b': 'Llama 3.1 8B', 'qwen3.5:9b': 'Qwen 3.5 9B', 'mistral:7b': 'Mistral 7B', 'gpt-4o': 'GPT-4o',
         'gemma4:12b': 'Gemma 4 12B', 'gpt-6.3-astra': 'gpt-6.3-astra'}

# Fig 1: ICITRI architecture without its embedded title (journal: no titles inside figures)
import os
if os.path.exists(f'{FIG}/fig1_architecture_ICITRI.png'):
    im = Image.open(f'{FIG}/fig1_architecture_ICITRI.png'); w, h = im.size
    im.crop((0, int(0.065 * h), w, h)).save(f'{FIG}/Figure1_architecture.png')

# Fig 2: guard verdicts per model (stacked shares)
F = pd.read_csv(f'{RUN}/q1_features.csv'); F = F[F.model != 'gpt-4o (ICITRI run)']
order = ['gpt-6.3-astra', 'gemma4:12b', 'gpt-4o', 'mistral:7b', 'qwen3.5:9b', 'llama3.1:8b']
cats = [('ACCEPT', 'Accepted', BLUE), ('REJECT_LOOKAHEAD', 'Lookahead leak', ORANGE),
        ('REJECT_TARGET', 'Target leak', AQUA), ('EXEC_ERROR', 'Not executable', GRAY)]
fig, ax = plt.subplots(figsize=(6.3, 2.8))
for i, m in enumerate(order):
    g = F[F.model == m]; left = 0
    for v, lab, col in cats:
        share = (g.verdict == v).mean() * 100
        ax.barh(i, share, left=left, color=col, edgecolor='white', linewidth=1.2, height=0.62, label=lab if i == 0 else None)
        if share >= 7:
            ax.text(left + share / 2, i, f'{share:.0f}', ha='center', va='center', fontsize=7.5,
                    color='white' if col in (BLUE, ORANGE) else INK)
        left += share
ax.set_yticks(range(len(order)), [f'{NAMES[m]} (n={len(F[F.model == m])})' for m in order])
ax.set_xlim(0, 100); ax.set_xlabel('Share of generated features (%)')
ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.42, 1.0), frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/Figure2_guard_verdicts.png'); plt.close(fig)

# Fig 3: judge bias with 95 % CI, two prompts
M = pd.read_csv(f'{RUN}/q3_judge_metrics.csv'); M = M[M.judge != 'gpt-4o (ICITRI run)']
jorder = ['llama3.1:8b', 'mistral:7b', 'gemma4:12b', 'gpt-4o', 'qwen3.5:9b', 'gpt-6.3-astra']
fig, ax = plt.subplots(figsize=(6.3, 2.9))
for k, (var, col, lab, off) in enumerate([('icitri', BLUE, 'Original prompt', -0.15), ('anchored', ORANGE, 'Anchored rubric', 0.15)]):
    for i, j in enumerate(jorder):
        r = M[(M.judge == j) & (M.variant == var)].iloc[0]
        lo, hi = [float(x) for x in r.bias_ci.strip('[]').replace(',', ' ').split()]
        ax.plot([lo, hi], [i + off] * 2, color=col, lw=2, solid_capstyle='round')
        ax.plot(r.bias, i + off, 'o', ms=6, color=col, mec='white', mew=1.5, label=lab if i == 0 else None)
ax.axvline(0, color=INK2, lw=1, ls='--')
ax.text(0.03, -0.55, 'no bias', color=INK2, fontsize=7.5, va='bottom')
ax.set_yticks(range(len(jorder)), [NAMES[j] for j in jorder]); ax.invert_yaxis()
ax.set_xlabel('Judge score minus human score (points on a 1 to 5 scale), 95 % CI')
ax.legend(loc='lower right', frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/Figure3_judge_bias.png'); plt.close(fig)

# Fig 4: error of the estimated mean vs number of human labels
P = pd.read_csv(f'{RUN}/q3_bias_correction.csv')
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ref = P[(P.judge == 'gpt-4o') & (P.variant == 'icitri')]
ax.plot(ref.n_labelled, ref.hum, color=GRAY, lw=2, ls='--', label='Human labels only')
for j, col in [('gpt-4o', BLUE), ('gpt-6.3-astra', AQUA)]:
    g = P[(P.judge == j) & (P.variant == 'icitri')]
    ax.plot(g.n_labelled, g.ppi, color=col, lw=2, marker='o', ms=5, mec='white', mew=1.2, label=f'{NAMES[j]} judge + correction')
ax.legend(loc='upper right', frameon=False, fontsize=8)
ax.set_xlim(3, 32); ax.set_xticks([5, 10, 15, 20, 30]); ax.set_ylim(0, 0.42)
ax.set_xlabel('Number of human-labelled items'); ax.set_ylabel('Absolute error of the\nestimated mean score')
fig.tight_layout(); fig.savefig(f'{FIG}/Figure4_label_budget.png'); plt.close(fig)
print('figures written')
