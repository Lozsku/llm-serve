"""Checkpoint 2 charts, drawn from the saved results: uv run docs/media/cp2_charts.py"""
import json
import matplotlib.pyplot as plt
import numpy as np

BG, INK, DIM, WAIT, WORK = '#0d1117', '#e6edf3', '#8b949e', '#484f58', '#ffe600'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'text.color': INK,
                     'axes.labelcolor': DIM, 'xtick.color': DIM, 'ytick.color': DIM, 'axes.edgecolor': WAIT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 12})


def results(batch, rate):
    return [json.load(open(f'experiments/cp2-static/batch{batch}-rate{rate}-rep{r}/results.json')) for r in (1, 2, 3)]


# 1. Same requests at 2 per second: one at a time against batches of 8
fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True)
for ax, batch, title in zip(axes, (1, 8), ('One at a time', 'Batches of up to 8')):
    for i, r in enumerate(results(batch, 2)[0]['requests']):
        ax.barh(i, r['first_token_s'], left=r['sent_s'], color=WAIT, height=0.75, label='until the first word' if i == 0 else None)
        ax.barh(i, r['latency_s'] - r['first_token_s'], left=r['sent_s'] + r['first_token_s'], color=WORK, height=0.75,
                label='words arriving' if i == 0 else None)
    ax.set(title=title, xlabel='seconds')
axes[0].set_ylabel('request, in order of arrival')
axes[0].invert_yaxis()
axes[0].legend(frameon=False, loc='lower left')
fig.suptitle('The same 64 requests, 2 per second', color=INK)
fig.tight_layout()
fig.savefig('docs/media/cp2-timeline.png', dpi=150)

# 2. One real batch, seat by seat: amber is an answer being written, grey is an empty seat waiting for the longest
workload = json.load(open('bench/workload.json'))
batches = [json.loads(line) for line in open('experiments/cp2-static/batch8-rate4-rep1/batches.jsonl')][3:]  # after the warm-up
first, full = 0, None
for b in batches:
    lengths = [r['max_tokens'] for r in workload[first:first + b['jobs']]]
    assert sum(lengths) == b['tokens'], 'batches should follow the order of arrival'
    first += b['jobs']
    if b['jobs'] == 8 and full is None:
        full = lengths
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(range(8), full, color=WORK, height=0.75, label='writing an answer')
ax.barh(range(8), [max(full) - n for n in full], left=full, color=WAIT, height=0.75, label='empty seat')
ax.invert_yaxis()
ax.set(xlabel='step', ylabel='seat', yticks=range(8), yticklabels=range(1, 9))
ax.set_title(f'One real batch: {1 - sum(full) / (8 * max(full)):.0%} of the seats are wasted')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
fig.tight_layout()
fig.savefig('docs/media/cp2-empty-seats.png', dpi=150)

# 3. What the GPU can do with every seat full
runs = json.load(open('experiments/cp2-batch-size/results.json'))
sizes = [int(b) for b in runs]
speed = [b / np.median([x['step_s'] for x in r]) for b, r in zip(sizes, runs.values())]
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(range(len(sizes)), speed, color=WORK, lw=2.5, marker='o')
for i, s in enumerate(speed):
    ax.text(i, s + max(speed) * 0.04, f'{s:.0f}', ha='center')
ax.set_xticks(range(len(sizes)), sizes)
ax.set(xlabel='people in the batch', ylabel='tokens per second', title='Every seat full: what batching can give', ylim=(0, max(speed) * 1.15))
fig.tight_layout()
fig.savefig('docs/media/cp2-batch-size.png', dpi=150)
