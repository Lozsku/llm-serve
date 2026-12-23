"""
What does the API layer cost? The same 128-token answer, three ways, taking turns. Start server.py first, then:

    uv run api_cost.py        # about a minute; loads a second copy of the model to call it directly
"""
import json
import os
import time
import httpx
import numpy as np
from model import generate, load

URL, REPEATS, N = 'http://127.0.0.1:8000/v1/completions', 12, 128
PROMPT = 'Once upon a time, there was a little robot who'
model, tok = load()
client = httpx.Client(timeout=60)


def direct():
    start = time.perf_counter()
    return [time.perf_counter() - start for _ in generate(model, tok.encode(PROMPT).ids, N)]


def whole():
    start = time.perf_counter()
    client.post(URL, json={'prompt': PROMPT, 'max_tokens': N, 'ignore_eos': True}).raise_for_status()
    return [time.perf_counter() - start]


def stream():
    start, times = time.perf_counter(), []
    with client.stream('POST', URL, json={'prompt': PROMPT, 'max_tokens': N, 'ignore_eos': True, 'stream': True}) as r:
        for line in r.iter_lines():
            if line.startswith('data: {'):
                times.append(time.perf_counter() - start)
    return times


ways = {'direct': direct, 'whole': whole, 'stream': stream}
for f in ways.values():  # warm up
    f(), f()
runs = {name: [] for name in ways}
for i in range(REPEATS):
    for name in list(ways)[i % 3:] + list(ways)[:i % 3]:  # rotate the order, so heat is shared fairly
        runs[name].append(ways[name]())
        time.sleep(0.2)
os.makedirs('experiments/cp1-api-cost', exist_ok=True)
json.dump(runs, open('experiments/cp1-api-cost/results.json', 'w'))
for name, r in runs.items():
    total, first = np.array([t[-1] for t in r]), np.array([t[0] for t in r])
    print(f'{name:7} total {np.median(total):.3f} s ({total.min():.3f}-{total.max():.3f})   first text {np.median(first) * 1000:.0f} ms')
