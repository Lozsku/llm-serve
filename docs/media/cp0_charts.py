"""Checkpoint 0 charts, drawn from the saved results: uv run docs/media/cp0_charts.py"""
import json
import matplotlib.pyplot as plt
import numpy as np

BG, INK, DIM, WAIT, WORK = '#0d1117', '#e6edf3', '#8b949e', '#484f58', '#fbbf24'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'text.color': INK,
                     'axes.labelcolor': DIM, 'xtick.color': DIM, 'ytick.color': DIM, 'axes.edgecolor': WAIT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 12})
RATES = ['0.5', '1', '2']
runs = {r: [json.load(open(f'experiments/cp0-naive/rate{r}-rep{i}/results.json')) for i in (1, 2, 3)] for r in RATES}

# 1. Every request as a bar: grey is waiting in line, amber is being served
fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
for ax, rate, title in zip(axes, ('0.5', '2'), ('Quiet: 0.5 requests per second', 'Overloaded: 2 requests per second')):
    for i, r in enumerate(runs[rate][0]['requests']):
        ax.barh(i, r['queue_s'], left=r['sent_s'], color=WAIT, height=0.7, label='waiting in line' if i == 0 else None)
        ax.barh(i, r['generate_s'], left=r['sent_s'] + r['queue_s'], color=WORK, height=0.7,
                label='being served' if i == 0 else None)
    ax.set(title=title, xlabel='seconds')
axes[0].set_ylabel('request, in order of arrival')
axes[0].invert_yaxis()
axes[0].legend(frameon=False, loc='lower left')
fig.tight_layout()
fig.savefig('docs/media/cp0-timeline.png', dpi=150)

# 2. Average latency split into waiting and serving; dots are the three repeats
fig, ax = plt.subplots(figsize=(8, 5))
for i, rate in enumerate(RATES):
    queue = np.mean([[r['queue_s'] for r in run['requests']] for run in runs[rate]])
    serve = np.mean([[r['generate_s'] for r in run['requests']] for run in runs[rate]])
    ax.bar(i, serve, color=WORK, width=0.55, label='being served' if i == 0 else None)
    ax.bar(i, queue, bottom=serve, color=WAIT, width=0.55, label='waiting in line' if i == 0 else None)
    ax.scatter([i] * 3, [np.mean([r['latency_s'] for r in run['requests']]) for run in runs[rate]], color=INK, s=18,
               zorder=3, label='each repeat' if i == 0 else None)
    ax.text(i, serve + queue + 0.3, f'{serve + queue:.1f} s', ha='center')
ax.set_xticks(range(3), [f'{r} per second' for r in RATES])
ax.set(ylabel='average seconds per request', title='The work stays the same. The line grows.')
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig('docs/media/cp0-latency.png', dpi=150)
