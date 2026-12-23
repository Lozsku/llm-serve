"""
Qwen3 in plain PyTorch: just enough to load the official weights and generate text with a KV cache.

The KV cache is the memory of a conversation: the keys and values of every token so far, so each new token runs
through the network alone. Its space is reserved up front, one slot per possible token.
"""
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

REPO = 'Qwen/Qwen3-0.6B'
MEMORY_LIMIT_GB = 5  # hard cap: PyTorch raises an error above this instead of freezing the Mac


def rotate(x, cos, sin):
    """RoPE: turn each pair of numbers by an angle that depends on the token's position."""
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head, self.n_kv, self.hs = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        d = c['hidden_size']
        self.q_proj = nn.Linear(d, self.n_head * self.hs, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv * self.hs, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv * self.hs, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.hs, d, bias=False)
        self.q_norm = nn.RMSNorm(self.hs, eps=c['rms_norm_eps'])
        self.k_norm = nn.RMSNorm(self.hs, eps=c['rms_norm_eps'])

    def forward(self, x, cos, sin, cache, pos, mask):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_head, self.hs)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv, self.hs)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.hs).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        keys, values = cache
        keys[:, :, pos:pos + T], values[:, :, pos:pos + T] = k, v
        k, v = keys[:, :, :pos + T], values[:, :, :pos + T]
        # each key/value head is shared by several query heads (GQA)
        k, v = [a.repeat_interleave(self.n_head // self.n_kv, dim=1) for a in (k, v)]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and T > 1)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h = c['hidden_size'], c['intermediate_size']
        self.gate_proj, self.up_proj = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(c['hidden_size'], eps=c['rms_norm_eps'])
        self.self_attn = Attention(c)
        self.post_attention_layernorm = nn.RMSNorm(c['hidden_size'], eps=c['rms_norm_eps'])
        self.mlp = MLP(c)

    def forward(self, x, cos, sin, cache, pos, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, pos, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c['vocab_size'], c['hidden_size'])
        self.layers = nn.ModuleList(Block(c) for _ in range(c['num_hidden_layers']))
        self.norm = nn.RMSNorm(c['hidden_size'], eps=c['rms_norm_eps'])

    def new_cache(self, batch, max_len):
        c, w = self.c, self.embed_tokens.weight
        shape = (batch, c['num_key_value_heads'], max_len, c['head_dim'])
        return [(torch.zeros(shape, dtype=w.dtype, device=w.device), torch.zeros(shape, dtype=w.dtype, device=w.device))
                for _ in self.layers]

    def forward(self, ids, cache, pos, pad=None):
        """
        Logits for the token after the last one in each row of `ids`, which start at column `pos` of the cache.
        `pad` says how many filler tokens each row starts with (None: no filler anywhere).
        """
        B, T = ids.shape
        assert T == 1 or pos == 0, 'the prompt goes in whole; after that, one token at a time'
        columns, mask = torch.arange(pos + T, device=ids.device), None
        positions = columns[None, pos:]
        if pad is not None:
            positions = (positions - pad[:, None]).clamp(min=0)  # the first real token is at position 0
            query = columns[pos:, None]
            # look only at real tokens in the past; filler looks at itself, because looking at nothing gives NaN
            mask = (((columns >= pad[:, None])[:, None] & (columns <= query)) | (columns == query))[:, None]
        hs = self.c['head_dim']
        freqs = 1.0 / self.c['rope_theta'] ** (torch.arange(0, hs, 2, device=ids.device).float() / hs)
        angles = positions[:, None, :, None].float() * freqs
        angles = torch.cat((angles, angles), dim=-1)
        x = self.embed_tokens(ids)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        for layer, kv in zip(self.layers, cache):
            x = layer(x, cos, sin, kv, pos, mask)
        return self.norm(x[:, -1]) @ self.embed_tokens.weight.T  # input and output share one embedding table


def load(device=None, dtype=torch.float16):
    device = device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(MEMORY_LIMIT_GB * 1e9 / torch.mps.recommended_max_memory())
    config = json.load(open(hf_hub_download(REPO, 'config.json')))
    with torch.device('meta'):
        model = Qwen3(config)
    weights = load_file(hf_hub_download(REPO, 'model.safetensors'))
    weights = {k.removeprefix('model.'): v.to(dtype) for k, v in weights.items() if k != 'lm_head.weight'}
    model.load_state_dict(weights, assign=True)
    return model.to(device).eval(), Tokenizer.from_file(hf_hub_download(REPO, 'tokenizer.json'))


@torch.inference_mode()
def generate(model, prompts, max_tokens, temperatures=None):
    """
    Answer several prompts (lists of token ids) together, yielding one new token id per prompt at each step.
    Shorter prompts get filler in front, so they all end in the same column. Temperature 0 is greedy.
    """
    device, longest = model.embed_tokens.weight.device, max(map(len, prompts))
    pads = [longest - len(p) for p in prompts]
    pad = torch.tensor(pads, device=device) if any(pads) else None
    temperatures = torch.tensor(temperatures or [0.0] * len(prompts), device=device)[:, None]
    sampling = bool((temperatures > 0).any())
    cache = model.new_cache(len(prompts), longest + max_tokens)
    x, pos = torch.tensor([[0] * n + p for n, p in zip(pads, prompts)], device=device), 0
    for _ in range(max_tokens):
        logits = model(x, cache, pos, pad)
        pos += x.shape[1]
        x = logits.argmax(-1, keepdim=True)
        if sampling:
            odds = torch.softmax(logits.float() / temperatures.clamp(min=0.01), -1)
            x = torch.where(temperatures > 0, torch.multinomial(odds, 1), x)
        yield x[:, 0].tolist()  # waits for the GPU, so timings taken here are real
