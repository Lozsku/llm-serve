"""
Does an answer change when it shares a batch with others? Mixed prompt lengths, each alone and then all together.

    uv run -m checks.check_batch cpu    # fp32: should match almost exactly
    uv run -m checks.check_batch mps    # fp16, as we serve it
"""
import json
import sys
import torch
from model import generate, load

device, N = sys.argv[1], 24
model, tok = load(device, torch.float32 if device == 'cpu' else torch.float16)
prompts = [tok.encode(r['prompt']).ids for r in json.load(open('bench/workload.json'))[:8]]


@torch.inference_mode()
def logits_for(rows, answers):
    """Logits at every step while both versions are fed the same answers, so one flipped token can't hide the rest."""
    longest = max(map(len, rows))
    pads = [longest - len(r) for r in rows]
    pad = torch.tensor(pads, device=device) if any(pads) else None
    cache, out = model.new_cache(len(rows), longest + N), []
    x, pos = torch.tensor([[0] * n + r for n, r in zip(pads, rows)], device=device), 0
    for i in range(N):
        out.append(model(x, cache, pos, pad).float().cpu())
        pos, x = pos + x.shape[1], torch.tensor([[a[i]] for a in answers], device=device)
    return torch.stack(out, 1)


answers = [[t[0] for t in generate(model, [p], N)] for p in prompts]
alone = torch.cat([logits_for([p], [a]) for p, a in zip(prompts, answers)])
together = logits_for(prompts, answers)
assert not together.isnan().any(), 'NaN in the batch'
flipped = alone.argmax(-1) != together.argmax(-1)
top2 = alone.topk(2).values
print(f'{device}: prompt lengths {[len(p) for p in prompts]}')
print(f'{device}: same top token {(~flipped).sum()}/{flipped.numel()}, largest logit difference {(alone - together).abs().max():.5f}')
print(f'{device}: gap between the top two choices where it flipped:', [round(g, 4) for g in (top2[..., 0] - top2[..., 1])[flipped].tolist()])
