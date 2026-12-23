"""Checkpoint 6 charts, drawn from the saved results: uv run docs/media/cp6_charts.py"""
import json
import matplotlib.pyplot as plt
import numpy as np

BG, INK, DIM, GREY = '#0d1117', '#e6edf3', '#8b949e', '#6e7681'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'text.color': INK,
                     'axes.labelcolor': DIM, 'xtick.color': DIM, 'ytick.color': INK, 'axes.edgecolor': GREY,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 12})
SERVERS = {'ours': ('llm-serve', '#ffe600'), 'vllm-equal': ('vLLM, same memory', '#00e676'),
           'vllm-eager': ('vLLM, nothing\ncompiled', '#ff9100'), 'vllm-default': ('vLLM, all the memory', '#ff1744')}


def load(server, run):
    return [json.load(open(f'experiments/cp6-vllm/{server}-rep{r}/{run}/results.json')) for r in (1, 2)]


def speed(server, run):
    return np.mean([d['summary']['output_tok_s'] for d in load(server, run)])


def writing(server, run):
    """People being answered at once, on average, and the time between two tokens of one answer (ms)."""
    people, gap = [], []
    for d in load(server, run):
        r = d['requests']
        busy = sum(q['latency_s'] - q['first_token_s'] for q in r)
        people.append(busy / (max(q['sent_s'] + q['latency_s'] for q in r) - min(q['sent_s'] for q in r)))
        gap.append(1000 * busy / sum(q['output_tokens'] - 1 for q in r))
    return np.mean(people), np.mean(gap)


def bars(ax, servers, values, title, unit='{:.0f}'):
    ax.barh([SERVERS[s][0] for s in servers], values, color=[SERVERS[s][1] for s in servers], height=0.6)
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.02, i, unit.format(v), va='center', color=INK)
    ax.set_title(title, fontsize=13)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)


fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, run, title in zip(axes, ('alone', 'mixed-flood', 'shared-flood'), ('One person alone', '192 people at once', '64 at once, shared instructions')):
    bars(ax, list(SERVERS), [speed(s, run) for s in SERVERS], title)
axes[0].invert_yaxis()
fig.suptitle('Tokens per second on the same GPU (Tesla T4), higher is better', fontsize=14)
fig.tight_layout()
fig.savefig('docs/media/cp6-speed.png', dpi=150)

pair = ['ours', 'vllm-equal']
numbers = [writing(s, 'mixed-flood') for s in pair]
fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), sharey=True)
bars(axes[0], pair, [n[0] for n in numbers], 'People answered at once\n(more is better)', '{:.1f}')
bars(axes[1], pair, [n[1] for n in numbers], 'Time per token of one answer, ms\n(less is better)')
bars(axes[2], pair, [speed(s, 'mixed-flood') for s in pair], 'Together: tokens per second\n(more is better)')
axes[0].invert_yaxis()
fig.suptitle('Where the gap comes from: 192 people at once, the same memory', fontsize=14)
fig.tight_layout()
fig.savefig('docs/media/cp6-why.png', dpi=150)
for s, (people, gap) in zip(pair, numbers):
    print(f'{s}: {people:.1f} people at once, {gap:.1f} ms per token')
