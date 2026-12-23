"""
How much does one more person in the batch cost? No server, just the model: uv run -m bench.batch_size
"""
import json
import os
import random
import time
import numpy as np
from engine import Engine
from model import load

SIZES, N, REPEATS = [1, 2, 4, 8, 16], 48, 4
model, tok = load()
prompt = tok.encode(json.load(open('bench/workload.json'))[3]['prompt']).ids
engine = Engine(model, max(SIZES), max(SIZES) * 256)
random.seed(1337)
runs = {b: [] for b in SIZES}
for i in range(REPEATS + 1):  # the first round is a warm-up
    for b in random.sample(SIZES, len(SIZES)):
        start = time.perf_counter()
        for _ in range(b):
            engine.join(prompt, N)
        joined = time.perf_counter()
        for _ in range(N):
            engine.step()
        if i:
            runs[b].append({'join_s': (joined - start) / b, 'step_s': (time.perf_counter() - joined) / N})
        engine.clear()
os.makedirs('experiments/cp3-batch-size', exist_ok=True)
json.dump(runs, open('experiments/cp3-batch-size/results.json', 'w'), indent=1)
print(f'prompt: {len(prompt)} tokens')
for b, r in runs.items():
    step, join = np.median([x['step_s'] for x in r]), np.median([x['join_s'] for x in r])
    print(f'batch {b:2}: joining {join * 1000:4.0f} ms per person, each step {step * 1000:5.1f} ms, {b / step:4.0f} tokens/s')
