"""
Pretend to be many users. Every run replays the same requests, so servers can be compared fairly.

    uv run -m bench.loadtest make                          # write workload.json and shared.json (once)
    uv run -m bench.loadtest run experiments/name 0.5      # send 0.5 requests per second on average, save the results
    uv run -m bench.loadtest run experiments/name 8 3      # a longer test: the same requests three times over
    uv run -m bench.loadtest run experiments/name 2 1 shared   # people talking to 3 chatbots, each with long instructions
    uv run -m bench.loadtest run experiments/name 0 1 workload x  # one at a time; every prompt starts with 'x', so nothing is known from before
"""
import asyncio
import json
import os
import random
import sys
import time
import httpx
import numpy as np

URL = 'http://127.0.0.1:8000/v1/completions'
N = 64  # requests per run (24 in checkpoints 0 and 1; the first 24 are the same)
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
    json.dump(requests, open('bench/workload.json', 'w'), indent=1)


RULES = ['be polite when someone asks about', 'never promise anything about', 'keep answers short when the topic is',
         'offer a second idea after talking about', 'ask one question before giving advice on', 'use simple words for']


def make_shared():
    """Chatbot traffic: 3 assistants with long instructions (about 900 tokens). Only the short question at the end differs."""
    rng = random.Random(1337)
    bots = [f'You are the assistant of {name}. Follow these rules.\n' +
            '\n'.join(f'Rule {i}: {rng.choice(RULES)} {rng.choice(TOPICS)}.' for i in range(1, 61))
            for name in ('a book shop', 'a travel agency', 'a science museum')]
    requests, t = [], 0.0
    for i in range(N):
        requests.append({'arrival': t, 'max_tokens': rng.choice([16, 32, 64, 128]),
                         'prompt': f'{rng.choice(bots)}\n\nVisitor {i}: tell me about {rng.choice(TOPICS)}.\nAssistant:'})
        t += rng.expovariate(1.0)
    json.dump(requests, open('bench/shared.json', 'w'), indent=1)


async def ask(client, prompt, max_tokens):
    """One streamed request, timed from the user's side: (first text, total, longest pause, output tokens).
    None if the server says it is busy."""
    start, first, last, pause, tokens = time.perf_counter(), None, None, 0.0, 0
    body = {'prompt': prompt, 'max_tokens': max_tokens, 'temperature': 0, 'ignore_eos': True, 'stream': True,
            'stream_options': {'include_usage': True}}
    async with client.stream('POST', URL, json=body) as response:
        if response.status_code == 503:
            return None
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith('data: {'):
                now = time.perf_counter() - start
                first, pause, last = first or now, max(pause, now - (last or now)), now
                tokens = (json.loads(line[6:]).get('usage') or {}).get('completion_tokens', tokens)
    assert tokens == max_tokens, 'the answer was cut short'
    return first, time.perf_counter() - start, pause, tokens


async def send(client, r, start, rate):
    await asyncio.sleep(max(0, r['arrival'] / rate - (time.perf_counter() - start)))
    sent = time.perf_counter() - start
    answer = await ask(client, r['prompt'], r['max_tokens'])
    if answer is None:
        return {'sent_s': sent, 'refused_after_s': time.perf_counter() - start - sent}
    first, latency, pause, tokens = answer
    return {'sent_s': sent, 'first_token_s': first, 'latency_s': latency, 'longest_pause_s': pause, 'output_tokens': tokens}


PATIENCE = 2.0  # seconds: a chat feels broken if nothing appears for longer than this


async def run(folder, rate, copies=1, workload='workload', tag=''):
    requests = json.load(open(f'bench/{workload}.json'))
    span = requests[-1]['arrival'] + 1
    requests = [{**r, 'arrival': r['arrival'] + span * c, 'prompt': (f'{tag}{c} ' if tag else '') + r['prompt']}
                for c in range(copies) for r in requests]
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(timeout=600, limits=limits) as client:
        for i, r in enumerate(requests[:3]):  # warm up: the GPU compiles its kernels on the first calls
            await ask(client, f'Warm up {i}. ' + r['prompt'], 16)  # a different start, so the prefix store learns nothing useful
        start = time.perf_counter()
        if rate:
            everyone = await asyncio.gather(*(send(client, r, start, rate) for r in requests))
        else:  # one at a time: how fast is it for one person?
            everyone = [await send(client, {**r, 'arrival': 0}, start, 1) for r in requests[:16]]
        total = time.perf_counter() - start
    results = [r for r in everyone if 'latency_s' in r]
    latency = np.array([r['latency_s'] for r in results])
    first = np.array([r['first_token_s'] for r in results])
    summary = {'rate': rate, 'requests': len(everyone), 'refused': len(everyone) - len(results), 'total_s': total,
               'in_time': int((first <= PATIENCE).sum()),
               'output_tok_s': sum(r['output_tokens'] for r in results) / total,
               'latency_p50': np.median(latency), 'latency_max': latency.max(),
               'first_token_p50': np.median(first), 'first_token_max': first.max(),
               'latency_p99': np.percentile(latency, 99), 'first_token_p99': np.percentile(first, 99),
               'token_ms_p50': np.median([1000 * (r['latency_s'] - r['first_token_s']) / (r['output_tokens'] - 1) for r in results]),
               'pause_p50': np.median([r['longest_pause_s'] for r in results])}
    os.makedirs(folder, exist_ok=True)
    json.dump({'summary': summary, 'requests': everyone}, open(f'{folder}/results.json', 'w'), indent=1)
    print(folder, ' '.join(f'{k}={v:.3g}' for k, v in summary.items()))


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        make()
        make_shared()
    else:
        folder, rate, copies, workload, tag = sys.argv[2:] + ['1', 'workload', ''][len(sys.argv) - 4:]
        asyncio.run(run(folder, float(rate), int(copies), workload, tag))
