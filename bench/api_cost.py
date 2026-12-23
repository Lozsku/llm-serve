"""
What does the API layer cost? The same 128-token answer, three ways, taking turns. Start server.py first, then:

    uv run -m bench.api_cost        # about a minute; loads a second copy of the model to call it directly
"""
import json
import os
import random
import time
import httpx
import numpy as np
from engine import generate
from model import load

URL, REPEATS, N = 'http://127.0.0.1:8000/v1/completions', 12, 128
PROMPT = 'Once upon a time, there was a little robot who'
model, tok = load()
client = httpx.Client(timeout=60)
random.seed(1337)


def direct(n=N):
    start = time.perf_counter()
    return [time.perf_counter() - start for _ in generate(model, tok.encode(PROMPT).ids, n)]


def whole(n=N):
    start = time.perf_counter()
    client.post(URL, json={'prompt': PROMPT, 'max_tokens': n, 'ignore_eos': True}).raise_for_status()
    return [time.perf_counter() - start]


def stream(n=N):
    start, times = time.perf_counter(), []
    with client.stream('POST', URL, json={'prompt': PROMPT, 'max_tokens': n, 'ignore_eos': True, 'stream': True}) as r:
        for line in r.iter_lines():
            if line.startswith('data: {'):
                times.append(time.perf_counter() - start)
    return times


ways = {'direct': direct, 'whole': whole, 'stream': stream}
for f in ways.values():  # warm up
    f(), f()
runs = {name: [] for name in ways}
for i in range(REPEATS):
    for name in random.sample(list(ways), 3):  # shuffled, so no way always follows the same one
        ways[name](8)  # untimed: the GPU needs ~25 ms to switch between this program and the server
        runs[name].append(ways[name]())
        time.sleep(0.2)
os.makedirs('experiments/cp1-api-cost', exist_ok=True)
json.dump(runs, open('experiments/cp1-api-cost/results.json', 'w'))
for name, r in runs.items():
    total, first = np.array([t[-1] for t in r]), np.array([t[0] for t in r])
    print(f'{name:7} total {np.median(total):.3f} s ({total.min():.3f}-{total.max():.3f})   first text {np.median(first) * 1000:.0f} ms')
