"""
Do answers stay the same while other people join and leave? 16 mixed prompts share 4 seats, each compared with being alone.

    uv run -m checks.check_batch cpu    # fp32
    uv run -m checks.check_batch mps    # fp16, as we serve it
"""
import json
import sys
import torch
from engine import Engine, generate
from model import load

device, SEATS = sys.argv[1], 4
model, tok = load(device, torch.float32 if device == 'cpu' else torch.float16)
jobs = [(tok.encode(r['prompt']).ids, min(r['max_tokens'], 40) - i % 5) for i, r in
        enumerate(json.load(open('bench/workload.json'))[:16])]
alone = [list(generate(model, ids, n)) for ids, n in jobs]

engine, line, seated, shared, moves = Engine(model, SEATS, 600), list(range(len(jobs))), [], [[] for _ in jobs], 0
while line or seated:
    while line and len(seated) < SEATS:
        j = line.pop(0)
        shared[j].append(engine.join(jobs[j][0]))
        seated.append(j)
    for j, t in zip(seated, engine.step()):
        shared[j].append(t)
    assert not engine.logits.isnan().any(), 'NaN'
    for seat in reversed(range(len(seated))):
        if len(shared[seated[seat]]) >= jobs[seated[seat]][1]:
            moves += seat != len(seated) - 1
            engine.leave(seat)
            seated[seat] = seated[-1]
            seated.pop()
same = sum(a == b for a, b in zip(alone, shared))
print(f'{device}: {same}/{len(jobs)} answers identical ({sum(map(len, shared))} tokens, {moves} seat moves)')
for j, (a, b) in enumerate(zip(alone, shared)):
    if a != b:
        i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        ids = jobs[j][0] + a[:i]
        with torch.inference_mode():
            top = model(torch.tensor([ids], device=device), model.new_cache(1, len(ids)), [0]).float().topk(2).values[0]
        print(f'  answer {j} differs from token {i}; the top two choices there were {top[0] - top[1]:.4f} apart')
