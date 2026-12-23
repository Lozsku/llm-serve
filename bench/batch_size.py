"""
How much does one more person in the batch cost? No server, just the model: uv run -m bench.batch_size
"""
import json
import os
import random
import time
import numpy as np
import torch
from model import generate, load

SIZES, N, REPEATS = [1, 2, 4, 8, 16], 48, 4
model, tok = load()
prompt = tok.encode(json.load(open('bench/workload.json'))[3]['prompt']).ids
random.seed(1337)
runs = {b: [] for b in SIZES}
for i in range(REPEATS + 1):  # the first round is a warm-up
    for b in random.sample(SIZES, len(SIZES)):
        start = time.perf_counter()
        times = [time.perf_counter() - start for _ in generate(model, [prompt] * b, N)]
        torch.mps.empty_cache()
        if i:
            runs[b].append({'first_s': times[0], 'step_s': (times[-1] - times[0]) / (N - 1)})
os.makedirs('experiments/cp2-batch-size', exist_ok=True)
json.dump(runs, open('experiments/cp2-batch-size/results.json', 'w'), indent=1)
print(f'prompt: {len(prompt)} tokens')
for b, r in runs.items():
    step, first = np.median([x['step_s'] for x in r]), np.median([x['first_s'] for x in r])
    print(f'batch {b:2}: first token {first * 1000:4.0f} ms, each step {step * 1000:5.1f} ms, {b / step:4.0f} tokens/s')
