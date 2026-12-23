"""Checkpoint 4 charts, drawn from the saved results: uv run docs/media/cp4_charts.py"""
import json
import matplotlib.pyplot as plt
import numpy as np

BG, INK, DIM, WAIT, WORK, RED = '#0d1117', '#e6edf3', '#8b949e', '#484f58', '#ffe600', '#ff1744'
ORANGE, GREEN = '#ff9100', '#00e676'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'text.color': INK,
                     'axes.labelcolor': DIM, 'xtick.color': DIM, 'ytick.color': DIM, 'axes.edgecolor': WAIT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 12})
SERVERS = {'seats8-noline': '8 seats,\nno limit', 'budget-noline': 'memory budget,\nno limit', 'budget-line8': 'memory budget,\nline of 8'}


def runs(name, rate=8):
    return [json.load(open(f'experiments/cp4-flood/{name}-rate{rate}-rep{r}/results.json')) for r in (1, 2)]


# 1. How long each person waited for the first words, by when they came
fig, ax = plt.subplots(figsize=(10, 5.2))
for name, color in (('seats8-noline', RED), ('budget-noline', ORANGE), ('budget-line8', WORK)):
    r = [r for r in runs(name)[0]['requests'] if 'first_token_s' in r]
    ax.plot([x['sent_s'] for x in r], [x['first_token_s'] for x in r], color=color, lw=2.5, label=SERVERS[name].replace('\n', ' '))
ax.axhline(2, color=INK, lw=1, ls=':')
ax.text(0, 2.3, 'patience: 2 s', color=INK, fontsize=10)
ax.set(xlabel='when they came (seconds)', ylabel='seconds until the first words', title='Without a limit, every newcomer waits longer than the last')
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, 0.95))
fig.tight_layout()
fig.savefig('docs/media/cp4-waiting.png', dpi=150)

# 2. What happened to all 192 people
fig, ax = plt.subplots(figsize=(9, 5.2))
for i, name in enumerate(SERVERS):
    s = [r['summary'] for r in runs(name)]
    in_time, refused = np.mean([x['in_time'] for x in s]), np.mean([x['refused'] for x in s])
    late, bottom = s[0]['requests'] - in_time - refused, 0
    for value, color, label, ink in ((in_time, GREEN, 'first words in time', '#000000'), (late, RED, 'answered too late', '#000000'),
                                     (refused, WAIT, 'told to try again', INK)):
        ax.bar(i, value, bottom=bottom, color=color, width=0.6, label=label if i == 0 else None)
        if value > 8:
            ax.text(i, bottom + value / 2, f'{value:.0f}', ha='center', va='center', color=ink)
        bottom += value
ax.set_xticks(range(3), SERVERS.values())
ax.set(ylabel='people', title='192 people at 8 per second')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=3)
fig.tight_layout()
fig.savefig('docs/media/cp4-outcomes.png', dpi=150)
