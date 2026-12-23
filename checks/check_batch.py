"""
Do answers stay the same while other people join and leave? 21 mixed prompts share a small table that keeps changing shape.
Prompts are read in pieces, or remembered from before. Each answer is compared with being alone.

    uv run -m checks.check_batch cpu    # fp32
    uv run -m checks.check_batch mps    # fp16, as we serve it
"""
import json
import sys
import torch
from engine import Engine, generate
from model import load

device = sys.argv[1]
model, tok = load(device, torch.float32 if device == 'cpu' else torch.float16)
jobs = [(tok.encode(r['prompt']).ids, min(r['max_tokens'], 40) - i % 5) for i, r in enumerate(json.load(open('bench/workload.json'))[:16])]
jobs.sort(key=lambda j: len(j[0]))
short, long = [j for j in jobs if len(j[0]) < 200], [j for j in jobs if len(j[0]) >= 200]
# short, a few brief long ones, short again, long: the table must grow, shrink and grow with people sitting at it
jobs = short[:4] + [(ids, 8) for ids, _ in long[:3]] + short[4:] + long[3:]
# then something to remember: three prompts again, and two that share only their first 300 tokens with one of them
jobs += [(ids, 12) for ids, _ in long[3:6]] + [(long[3][0][:300] + s[0], 12) for s in short[:2]]
alone = [list(generate(model, ids, n)) for ids, n in jobs]

engine, line, seated, reader = Engine(model, 6, 2048, prefix_cells=2048), list(range(len(jobs))), [], None
shared, moves, known, shapes = [[] for _ in jobs], 0, 0, []
while line or seated or reader is not None:
    if reader is None and line and engine.room(len(jobs[line[0]][0]) + jobs[line[0]][1]):
        reader = line.pop(0)
        known += engine.start(*jobs[reader])
        shapes += [engine.shape] if engine.shape not in shapes[-1:] else []
    if reader is not None and (t := engine.read(50)) is not None:  # 50 tokens at a time, while the others write
        shared[reader].append(t)
        seated.append(reader)
        reader = None
    if seated:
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
print(f'{device}: {same}/{len(jobs)} answers identical ({sum(map(len, shared))} tokens, {moves} seat moves, '
      f'{known} prompt tokens remembered, tables {shapes})')
assert len(shapes) > 2 and known > 1000, 'the check did not exercise the table or the prefix store'
for j, (a, b) in enumerate(zip(alone, shared)):
    if a != b:
        i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        ids = jobs[j][0] + a[:i]
        with torch.inference_mode():
            top = model(torch.tensor([ids], device=device), model.new_cache(1, len(ids)), [0]).float().topk(2).values[0]
        print(f'  answer {j} differs from token {i}; the top two choices there were {top[0] - top[1]:.4f} apart')
