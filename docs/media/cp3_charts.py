"""Checkpoint 3 charts, drawn from the saved results: uv run docs/media/cp3_charts.py"""
import json
import matplotlib.pyplot as plt
import numpy as np

BG, INK, DIM, WAIT, WORK = '#0d1117', '#e6edf3', '#8b949e', '#484f58', '#ffe600'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'text.color': INK,
                     'axes.labelcolor': DIM, 'xtick.color': DIM, 'ytick.color': DIM, 'axes.edgecolor': WAIT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 12})
MODES = ('static', 'continuous')


def results(mode, rate):
    return [json.load(open(f'experiments/cp3-continuous/{mode}-rate{rate}-rep{r}/results.json')) for r in (1, 2)]


# 1. The same 64 requests at 4 per second
fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True)
for ax, mode in zip(axes, MODES):
    for i, r in enumerate(results(mode, 4)[0]['requests']):
        ax.barh(i, r['first_token_s'], left=r['sent_s'], color=WAIT, height=0.75, label='until the first word' if i == 0 else None)
        ax.barh(i, r['latency_s'] - r['first_token_s'], left=r['sent_s'] + r['first_token_s'], color=WORK, height=0.75,
                label='words arriving' if i == 0 else None)
    ax.set(title=f'{mode.capitalize()} batching', xlabel='seconds')
axes[0].set_ylabel('request, in order of arrival')
axes[0].invert_yaxis()
axes[1].legend(frameon=False, loc='upper right')
fig.suptitle('The same 64 requests, 4 per second, 8 seats', color=INK)
fig.tight_layout()
fig.savefig('docs/media/cp3-timeline.png', dpi=150)

# 2. Speed and waiting, side by side; dots are the repeats
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, key, title, unit in ((axes[0], 'output_tok_s', 'Tokens per second (higher is better)', '{:.0f}'),
                             (axes[1], 'latency_p50', 'Median wait for a full answer (lower is better)', '{:.1f} s')):
    top = max(r['summary'][key] for m in MODES for rate in (2, 4) for r in results(m, rate))
    for i, rate in enumerate((2, 4)):
        for dx, mode, color in ((-0.2, 'static', WAIT), (0.2, 'continuous', WORK)):
            values = [r['summary'][key] for r in results(mode, rate)]
            ax.bar(i + dx, np.mean(values), width=0.36, color=color, label=mode if i == 0 else None)
            ax.scatter([i + dx] * len(values), values, color=INK, s=16, zorder=3)
            ax.text(i + dx, max(values) + top * 0.03, unit.format(np.mean(values)), ha='center')
    ax.set_xticks([0, 1], ['2 per second', '4 per second'])
    ax.set(title=title, ylim=(0, top * 1.15))
axes[0].legend(frameon=False, loc='upper left')
fig.tight_layout()
fig.savefig('docs/media/cp3-compare.png', dpi=150)
