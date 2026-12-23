"""
Pretend to be many users. Every run replays the same requests (workload.json), so servers can be compared fairly.

    uv run loadtest.py make                          # write workload.json (once)
    uv run loadtest.py run experiments/name 0.5      # send 0.5 requests per second on average, save the results
"""
import asyncio
import json
import os
import random
import sys
import time
import httpx
import numpy as np

URL = 'http://127.0.0.1:8000/generate'
N = 24  # requests per run
TOPICS = ['a lighthouse', 'the ocean', 'a lost key', 'volcanoes', 'a small robot', 'the moon', 'bread', 'an old train']


def make():
    """Mixed traffic: short and long prompts, short and long answers, random (Poisson) arrivals."""
    rng = random.Random(1337)
    requests, t = [], 0.0
    for i in range(N):
        notes = ' '.join(f'Note {j}: {rng.choice(TOPICS)} reminds me of {rng.choice(TOPICS)}.'
                         for j in range(rng.choice([2, 8, 32])))
        requests.append({'arrival': t, 'max_tokens': rng.choice([16, 32, 64, 128]),
                         'prompt': f'{notes}\nWrite a short story about {rng.choice(TOPICS)}.\n'})
        t += rng.expovariate(1.0)  # at 1 request per second; `run` stretches or squeezes this
    json.dump(requests, open('workload.json', 'w'), indent=1)


async def send(client, r, start, rate):
    await asyncio.sleep(max(0, r['arrival'] / rate - (time.perf_counter() - start)))
    sent = time.perf_counter()
    response = await client.post(URL, json={'prompt': r['prompt'], 'max_tokens': r['max_tokens'], 'ignore_eos': True})
    response.raise_for_status()
    out = response.json()
    return {'sent_s': sent - start, 'latency_s': time.perf_counter() - sent, **out}


async def run(folder, rate):
    requests = json.load(open('workload.json'))
    async with httpx.AsyncClient(timeout=600) as client:
        for r in requests[:3]:  # warm up: the GPU compiles its kernels on the first calls
            await client.post(URL, json={'prompt': r['prompt'], 'max_tokens': 16, 'ignore_eos': True})
        start = time.perf_counter()
        results = await asyncio.gather(*(send(client, r, start, rate) for r in requests))
        total = time.perf_counter() - start
    latency = np.array([r['latency_s'] for r in results])
    first = np.array([r['queue_s'] + r['first_token_s'] for r in results])  # when the first token existed
    tokens, busy = sum(r['output_tokens'] for r in results), sum(r['generate_s'] for r in results)
    summary = {'rate': rate, 'requests': len(results), 'total_s': total, 'output_tok_s': tokens / total,
               'busy_tok_s': tokens / busy, 'busy_share': busy / total,
               'latency_p50': np.percentile(latency, 50), 'latency_p99': np.percentile(latency, 99),
               'first_token_p50': np.percentile(first, 50), 'first_token_p99': np.percentile(first, 99),
               'queue_p50': np.percentile([r['queue_s'] for r in results], 50)}
    os.makedirs(folder, exist_ok=True)
    json.dump({'summary': summary, 'requests': results}, open(f'{folder}/results.json', 'w'), indent=1)
    print(folder, ' '.join(f'{k}={v:.3g}' for k, v in summary.items()))


if __name__ == '__main__':
    make() if sys.argv[1] == 'make' else asyncio.run(run(sys.argv[2], float(sys.argv[3])))
