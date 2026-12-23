"""Checkpoint 5 chart, drawn from the saved results: uv run docs/media/cp5_charts.py"""
import json
import matplotlib.pyplot as plt
import numpy as np

BG, INK, DIM, GREY, YELLOW = '#0d1117', '#e6edf3', '#8b949e', '#6e7681', '#ffe600'
RED, ORANGE, GREEN = '#ff1744', '#ff9100', '#00e676'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'text.color': INK,
                     'axes.labelcolor': DIM, 'xtick.color': DIM, 'ytick.color': INK, 'axes.edgecolor': GREY,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 12})
SERVERS = {'neither': 'neither', 'pieces': 'pieces of 128', 'pieces512': 'pieces of 512', 'remember': 'remember'}


def mean(name, key):
    return np.mean([json.load(open(f'experiments/cp5-prefix/shared-{name}-rate3-rep{r}/results.json'))['summary'][key] for r in (1, 2)])


fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, key, title, unit in ((axes[0], 'first_token_p50', 'Wait for the first words (s)', '{:.2f}'),
                             (axes[1], 'pause_p50', 'Typical longest pause (s)', '{:.2f}'),
                             (axes[2], 'output_tok_s', 'Tokens per second', '{:.0f}')):
    values = [mean(name, key) for name in SERVERS]
    ax.barh(list(SERVERS.values()), values, color=[RED, ORANGE, YELLOW, GREEN], height=0.6)
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.02, i, unit.format(v), va='center', color=INK)
    ax.set_title(title, fontsize=13)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
axes[0].invert_yaxis()
fig.suptitle('64 people, 3 chatbots with long instructions, 3 people per second', fontsize=14)
fig.tight_layout()
fig.savefig('docs/media/cp5-prefix.png', dpi=150)
