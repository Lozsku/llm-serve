"""
Live numbers for dashboards, in the text format Prometheus reads (GET /metrics).

Counters only go up; Prometheus turns them into rates. Histograms count how many values fell under each limit, which is
enough to draw p50 and p99 later.
"""
from collections import defaultdict

LIMITS = {'first_token_seconds': [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60],
          'request_seconds': [0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300],
          'step_seconds': [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]}
counters = defaultdict(float)
# every name exists from the start, so a dashboard shows 0 instead of "no data"
for result in ('stop', 'length', 'gone', 'error', 'refused', 'too_long'):
    counters[f'requests_total{{result="{result}"}}'] = 0
for name in ('output_tokens_total', 'prompt_tokens_total', 'remembered_tokens_total'):
    counters[name] = 0
for name, limits in LIMITS.items():
    for limit in [*limits, '+Inf']:
        counters[f'{name}_bucket{{le="{limit}"}}'] = 0
    counters[f'{name}_sum'] = counters[f'{name}_count'] = 0


def add(name, n=1):
    counters[name] += n


def observe(name, seconds):
    for limit in LIMITS[name]:
        if seconds <= limit:
            counters[f'{name}_bucket{{le="{limit}"}}'] += 1
    counters[f'{name}_bucket{{le="+Inf"}}'] += 1
    counters[f'{name}_sum'] += seconds
    counters[f'{name}_count'] += 1


def text(**gauges):
    """Everything, one number per line. Gauges are values that go up and down, read at this moment."""
    lines, seen = [], set()
    for key, value in [*counters.items(), *gauges.items()]:
        name = key.split('{')[0]
        for ending in ('_bucket', '_sum', '_count'):
            name = name.removesuffix(ending)
        if name not in seen:
            seen.add(name)
            lines.append(f'# TYPE llm_{name} {"histogram" if name in LIMITS else "gauge" if name in gauges else "counter"}')
        lines.append(f'llm_{key} {value}')
    return '\n'.join(lines) + '\n'
