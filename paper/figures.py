"""
Every figure of the paper, drawn from the saved results (experiments/*/results.json), in print style: white background,
Times-like serif (STIX), colorblind-safe colors (Okabe-Ito), vector PDF sized for a 6.5-inch text column.

    uv run paper/figures.py      # writes paper/figures/*.pdf
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 9,
    'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 3,
    'ytick.major.size': 3, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'axes.grid': True,
    'grid.color': '#e3e3e3', 'grid.linewidth': 0.5, 'axes.axisbelow': True, 'lines.linewidth': 1.4,
})
BLUE, ORANGE, GREEN, RED, SKY, GRAY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#56B4E9', '#8c8c8c'
FULL = 6.5


def runs(path, reps=(1, 2)):
    """All repeats of one run. `path` has {} where the repeat number goes."""
    return [json.load(open('experiments/' + path.format(r) + '/results.json')) for r in reps]


def values(path, key, reps=(1, 2)):
    return [d['summary'][key] for d in runs(path, reps)]


def save(fig, name):
    fig.savefig(f'paper/figures/{name}.pdf')
    plt.close(fig)
    print('saved', name)


def label(ax, text):
    ax.set_title(text, loc='left', fontsize=9, fontweight='bold', pad=4)


def bars(ax, x, groups, colors, fmt, width=0.62):
    """One bar per group at the mean of its repeats, with a dot per repeat and the mean written above."""
    for i, v, c in zip(x, groups, colors):
        ax.bar(i, np.mean(v), width=width, color=c, zorder=2)
        ax.scatter([i] * len(v), v, s=5, color='black', zorder=3, linewidths=0)
        ax.annotate(fmt.format(np.mean(v)), (i, max(v)), textcoords='offset points', xytext=(0, 3), ha='center', fontsize=7.5)
    ax.grid(axis='x', visible=False)


# 1. The whole project: the same 64 requests on each version of the server -------------------------------------------
steps = [('One at a\ntime, 2/s', 'cp2-static/batch1-rate2-rep{}', (1, 2, 3)), ('Static\nbatching', 'cp3-continuous/static-rate4-rep{}', (1, 2)),
         ('Continuous\nbatching', 'cp3-continuous/continuous-rate4-rep{}', (1, 2)), ('Memory\nbudget', 'cp4-flood/budget-noline-rate4-rep{}', (1, 2)),
         ('Prefix\ncache', 'cp5-prefix/workload-both512-rate4-rep{}', (1, 2))]
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.2))
colors = [GRAY, GRAY, BLUE, BLUE, BLUE]
bars(a, range(5), [values(p, 'output_tok_s', r) for _, p, r in steps], colors, '{:.0f}')
bars(b, range(5), [values(p, 'first_token_p50', r) for _, p, r in steps], colors, '{:.2g}')
for ax in (a, b):
    ax.set_xticks(range(5), [s[0] for s in steps], fontsize=6.8)
a.set(ylabel='output tokens per second', ylim=(0, 265))
b.set(ylabel='median time to first token (s)', yscale='log', ylim=(0.03, 40))
label(a, '(a) Throughput')
label(b, '(b) Waiting for the first token')
fig.tight_layout(w_pad=2)
save(fig, 'progress')

# 2. What one more seat costs, and what length costs -----------------------------------------------------------------
size = {int(k): 1000 * np.median([x['step_s'] for x in v]) for k, v in json.load(open('experiments/cp2-batch-size/results.json')).items()}
cost = json.load(open('experiments/cp2-step-cost/results.json'))
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.1))
a.plot(list(size), [n / t * 1000 for n, t in size.items()], 'o-', color=BLUE, ms=4, label='measured')
a.plot(list(size), [n / size[1] * 1000 for n in size], '--', color=GRAY, lw=1, label='if extra seats were free')
for n, t in size.items():
    a.annotate(f'{t:.1f} ms', (n, n / t * 1000), textcoords='offset points', xytext=(5, -9), fontsize=7)
a.set_xscale('log', base=2)
a.set_xticks(list(size), list(size))
a.set(xlabel='sequences in the batch', ylabel='tokens per second', ylim=(0, 900), xlim=(0.85, 24))
a.legend(loc='upper left')
label(a, '(a) Batch size (110-token prompts)')
names = ['short prompts', 'long prompts', 'long, one filler token', 'mixed lengths, filler']
bars(b, range(4), [[1000 * x['step_s'] for x in v] for v in cost.values()], [BLUE, ORANGE, ORANGE, ORANGE], '{:.1f}')
b.set_xticks(range(4), [n.replace(', ', ',\n').replace(' prompts', '\nprompts') for n in names], fontsize=7)
b.set(ylabel='ms per step, batch of 8', ylim=(0, 37))
label(b, '(b) Prompt length')
fig.tight_layout(w_pad=2.5)
save(fig, 'batch')

# 3. Static against continuous, request by request -------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7), sharex=True, sharey=True)
for ax, mode, title in zip(axes, ('static', 'continuous'), ('(a) Static batching', '(b) Continuous batching')):
    for i, r in enumerate(runs(f'cp3-continuous/{mode}-rate4-rep{{}}')[0]['requests']):
        ax.barh(i, r['first_token_s'], left=r['sent_s'], color='#cfcfcf', height=0.8, label='waiting for the first token' if i == 0 else None)
        ax.barh(i, r['latency_s'] - r['first_token_s'], left=r['sent_s'] + r['first_token_s'], color=BLUE, height=0.8,
                label='generating' if i == 0 else None)
    ax.set_xlabel('seconds since the start')
    ax.grid(axis='y', visible=False)
    label(ax, title)
axes[0].set_ylabel('request, by arrival')
axes[0].invert_yaxis()
axes[1].legend(loc='upper right')
fig.tight_layout(w_pad=1.5)
save(fig, 'timeline')

# 4. Too many requests -----------------------------------------------------------------------------------------------
flood = {'seats8-noline': ('8 seats, no limit', GRAY), 'budget-noline': ('memory budget, no limit', ORANGE), 'budget-line8': ('memory budget, queue of 8', BLUE)}
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw={'width_ratios': [1.25, 1]})
for name, (text, color) in flood.items():
    r = [q for q in runs(f'cp4-flood/{name}-rate8-rep{{}}')[0]['requests'] if 'first_token_s' in q]
    a.plot([q['sent_s'] for q in r], [q['first_token_s'] for q in r], color=color, label=text)
a.axhline(2, color='black', lw=0.7, ls=':')
a.text(20.4, 3.3, '2 s', fontsize=7, ha='right')
a.set(xlabel='arrival time (s)', ylabel='time to first token (s)')
a.legend(loc='upper left')
label(a, '(a) Each request, by arrival')
for i, name in enumerate(flood):
    good, refused = (np.mean(values(f'cp4-flood/{name}-rate8-rep{{}}', k)) for k in ('in_time', 'refused'))
    bottom = 0
    for v, c, text in ((good, GREEN, 'first token within 2 s'), (192 - good - refused, RED, 'later'), (refused, '#cfcfcf', 'refused at once')):
        b.barh(i, v, left=bottom, color=c, height=0.55, label=text if i == 0 else None)
        if v:
            b.text(bottom + v / 2, i, f'{v:.0f}', ha='center', va='center', fontsize=7.5, color='black' if c == '#cfcfcf' else 'white')
        bottom += v
b.set_yticks(range(3), ['8 seats,\nno limit', 'budget,\nno limit', 'budget,\nqueue of 8'])
b.invert_yaxis()
b.set(xlabel='requests (of 192)', xlim=(0, 192))
b.grid(visible=False)
b.legend(loc='upper center', bbox_to_anchor=(0.42, -0.24), ncol=3, columnspacing=0.8, handlelength=1, fontsize=6.8)
label(b, '(b) What happened to them')
fig.tight_layout(w_pad=1.5)
save(fig, 'flood')

# 5. Prefix cache and chunked prefill, each alone, and on the control -------------------------------------------------
shared = {'neither': 'neither', 'pieces': 'chunks\nof 128', 'pieces512': 'chunks\nof 512', 'remember': 'prefix\ncache', 'both': 'cache +\n128'}
control = {'neither': 'neither', 'both': 'cache +\n128', 'both512': 'cache +\n512'}
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.1), gridspec_kw={'width_ratios': [5, 5, 3.2]})
color = {'neither': GRAY, 'pieces': ORANGE, 'pieces512': ORANGE, 'remember': BLUE, 'both': GREEN, 'both512': GREEN}
for ax, load, names, key, title, top in ((axes[0], 'shared-{}-rate3', shared, 'first_token_p50', '(a) First token, shared (s)', 6.6),
                                         (axes[1], 'shared-{}-rate3', shared, 'pause_p50', '(b) Longest pause, shared (s)', 0.45),
                                         (axes[2], 'workload-{}-rate4', control, 'first_token_p50', '(c) First token, control (s)', 0.66)):
    bars(ax, range(len(names)), [values('cp5-prefix/' + load.format(n) + '-rep{}', key) for n in names], [color[n] for n in names], '{:.2f}')
    ax.set_xticks(range(len(names)), names.values(), fontsize=6.3)
    ax.set_ylim(0, top)
    ax.set_title(title, loc='left', fontsize=8, fontweight='bold', pad=4)
fig.tight_layout(w_pad=1)
save(fig, 'prefix')

# 6. Against vLLM ----------------------------------------------------------------------------------------------------
servers = {'ours': ('llm-serve', BLUE), 'vllm-equal': ('vLLM, equal\nmemory', ORANGE), 'vllm-eager': ('vLLM, equal,\neager', SKY), 'vllm-default': ('vLLM,\ndefault', GRAY)}
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.1))
for ax, run, title, top in zip(axes, ('alone', 'mixed-flood', 'shared-flood'), ('(a) One at a time', '(b) 192 at once', '(c) 64 at once, shared'), (142, 870, 410)):
    bars(ax, range(4), [values(f'cp6-vllm/{s}-rep{{}}/{run}', 'output_tok_s') for s in servers], [c for _, c in servers.values()], '{:.0f}')
    ax.set_xticks(range(4), [n for n, _ in servers.values()], fontsize=5.2)
    ax.set_ylim(0, top)
    label(ax, title)
axes[0].set_ylabel('output tokens per second')
fig.tight_layout(w_pad=1)
save(fig, 'vllm')

# 7. Four failures ---------------------------------------------------------------------------------------------------
d = json.load(open('experiments/cp7-failures/results.json'))
fig, (a, b) = plt.subplots(2, 1, figsize=(FULL, 2.7), sharex=True, gridspec_kw={'height_ratios': [1.5, 1]})
kinds = {'answered': ('answered', GREEN, 'o'), 'told to try again': ('told to retry', ORANGE, 's'), 'no connection': ('no connection', RED, 'x'),
         'gave up': ('gave up', 'black', 'x')}
for kind, (text, color, marker) in kinds.items():
    v = [q for q in d['visitors'] if q['result'] == kind]
    a.scatter([q['came'] for q in v], [q['took'] for q in v], s=9, color=color, marker=marker, linewidths=0.9 if marker == 'x' else 0, label=text)
a.set_ylabel('request took (s)')
a.set_ylim(-1, None)
a.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.12), columnspacing=1, handletextpad=0.2)
for f in d['broken']:
    for ax in (a, b):
        ax.axvline(f['began'], color='black', lw=0.7, ls=':')
    a.annotate(f['name'], (f['began'], 1.02), xycoords=('data', 'axes fraction'), fontsize=7.5, ha='center')
names = ['Server down', 'Model stuck', 'Too many people']
for i, name in enumerate(names):
    b.barh([i] * len(d['alerts'][name]), 1, left=d['alerts'][name], color=RED, height=0.55)
b.set_yticks(range(3), names)
b.invert_yaxis()
b.set(xlabel='seconds since the start', xlim=(0, 222))
b.grid(axis='y', visible=False)
fig.tight_layout(h_pad=0.4)
save(fig, 'failures')
