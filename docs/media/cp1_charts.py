"""Checkpoint 1 charts, drawn from the saved results: uv run docs/media/cp1_charts.py"""
import json
import matplotlib.pyplot as plt
import numpy as np

BG, INK, DIM, WAIT, WORK = '#0d1117', '#e6edf3', '#8b949e', '#484f58', '#fbbf24'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'text.color': INK,
                     'axes.labelcolor': DIM, 'xtick.color': DIM, 'ytick.color': DIM, 'axes.edgecolor': WAIT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 12})

# 1. One answer, two ways to receive it
runs = json.load(open('experiments/cp1-api-cost/results.json'))
stream = sorted(runs['stream'], key=lambda t: t[-1])[len(runs['stream']) // 2]  # the median run
whole = float(np.median([t[-1] for t in runs['whole']]))
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.step([0] + stream, np.linspace(0, 100, len(stream) + 1), where='post', color=WORK, lw=2.5, label='streamed')
ax.plot([0, whole, whole, whole * 1.08], [0, 0, 100, 100], color=DIM, lw=2.5, label='all at once')
ax.set(xlabel='seconds since asking', ylabel='% of the answer on screen', title='Same answer, same total time, no blank screen')
ax.legend(frameon=False, loc='upper left')
fig.tight_layout()
fig.savefig('docs/media/cp1-words.png', dpi=150)

# 2. What streaming buys you, quiet and overloaded; dots are the three repeats
fig, ax = plt.subplots(figsize=(8, 5))
for i, rate in enumerate(('0.5', '2')):
    s = [json.load(open(f'experiments/cp1-stream/rate{rate}-rep{r}/results.json'))['summary'] for r in (1, 2, 3)]
    for dx, key, color, label in ((-0.2, 'first_token_p50', WORK, 'first words'), (0.2, 'latency_p50', WAIT, 'full answer')):
        values = [x[key] for x in s]
        ax.bar(i + dx, np.mean(values), width=0.36, color=color, label=label if i == 0 else None)
        ax.scatter([i + dx] * 3, values, color=INK, s=16, zorder=3)
        ax.text(i + dx, max(values) + 0.15, f'{np.mean(values):.2g} s', ha='center')
ax.set_xticks([0, 1], ['quiet: 0.5 per second', 'overloaded: 2 per second'])
ax.set(ylabel='median seconds', title='Streaming hides the writing, not the line')
ax.legend(frameon=False, loc='upper left')
fig.tight_layout()
fig.savefig('docs/media/cp1-first-words.png', dpi=150)
