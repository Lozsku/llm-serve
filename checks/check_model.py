"""
Is our Qwen3 the real Qwen3? Compare with Hugging Face's version.

    uv run -m checks.check_model reference   # Hugging Face on the CPU in fp32: saves its logits and text
    uv run -m checks.check_model cpu         # ours, same settings: logits should match almost exactly
    uv run -m checks.check_model mps         # ours as we serve it (fp16 on the GPU): small differences expected
"""
import sys
import torch
from model import REPO, load

PROMPTS = ['The capital of France is', 'Once upon a time, there was a little robot who',
           'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n']
N, FILE = 24, 'experiments/reference.pt'
mode = sys.argv[1]

if mode == 'reference':
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(REPO), AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32)
    out = []
    for p in PROMPTS:
        ids = tok(p, return_tensors='pt').input_ids
        with torch.inference_mode():
            r = model.generate(ids, max_new_tokens=N, min_new_tokens=N, do_sample=False, return_dict_in_generate=True)
            # raw logits at every generated position, reading the whole text at once (no cache)
            logits = model(r.sequences).logits[0, ids.shape[1] - 1:-1]
        out.append({'ids': ids[0].tolist(), 'new': r.sequences[0, ids.shape[1]:].tolist(), 'logits': logits.clone()})
    torch.save(out, FILE)
    print('saved', FILE)
else:
    model, tok = load(mode, torch.float32 if mode == 'cpu' else torch.float16)
    for p, ref in zip(PROMPTS, torch.load(FILE)):
        assert tok.encode(p).ids == ref['ids'], 'tokenizers disagree'
        # feed the reference's tokens, so every position is compared even if a near-tie would flip one choice
        cache, x, pos, logits = model.new_cache(1, len(ref['ids']) + N), ref['ids'], 0, []
        with torch.inference_mode():
            for t in ref['new']:
                logits.append(model(torch.tensor([x], device=mode), cache, [pos])[0].float().cpu())
                pos, x = pos + len(x), [t]
        logits = torch.stack(logits)
        same = (logits.argmax(-1) == ref['logits'].argmax(-1)).sum().item()
        print(f'{mode}: same top token {same}/{N}, largest logit difference {(logits - ref["logits"]).abs().max():.5f}'
              f'  | {p!r} -> {tok.decode(ref["new"])[:60]!r}')
