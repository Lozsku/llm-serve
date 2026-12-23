"""
(Record: runs with the code of commit 37303b3, not later versions.) Why is a step slower under load than in batch_size.py? Batches of 8, changing one thing at a time: uv run -m bench.step_cost
"""
import json
import os
import random
import time
import numpy as np
import torch
from model import generate, load

N, REPEATS = 48, 4
model, tok = load()
prompts = [tok.encode(r['prompt']).ids for r in json.load(open('bench/workload.json'))[:8]]
long = max(prompts, key=len)
ways = {'short prompts, no filler': [long[:110]] * 8,
        'long prompts, no filler': [long] * 8,
        'long prompts, one filler token': [long] * 7 + [long[1:]],  # same work, but needs a mask
        'mixed prompts with filler': prompts}
random.seed(1337)
runs = {w: [] for w in ways}
for i in range(REPEATS + 1):  # the first round is a warm-up
    for w in random.sample(list(ways), len(ways)):
        start = time.perf_counter()
        times = [time.perf_counter() - start for _ in generate(model, ways[w], N)]
        torch.mps.empty_cache()
        if i:
            runs[w].append({'first_s': times[0], 'step_s': (times[-1] - times[0]) / (N - 1)})
os.makedirs('experiments/cp2-step-cost', exist_ok=True)
json.dump(runs, open('experiments/cp2-step-cost/results.json', 'w'), indent=1)
for w, r in runs.items():
    steps = [x['step_s'] * 1000 for x in r]
    print(f'{w:32} first token {np.median([x["first_s"] for x in r]) * 1000:4.0f} ms, each step {np.median(steps):.1f} ms ({min(steps):.1f}-{max(steps):.1f})')
