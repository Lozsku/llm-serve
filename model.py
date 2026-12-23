"""
Qwen3 in plain PyTorch: just enough to load the official weights and run them with a KV cache.

The KV cache is the memory of a conversation: the keys and values of every token so far, so each new token runs
through the network alone. Its space is reserved up front, one slot per possible token.
"""
import json
import os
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

    def forward(self, x, cos, sin, cache, pos, end, mask):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_head, self.hs)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv, self.hs)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.hs).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        keys, values = cache
        if T > 1:  # a prompt, or the next piece of one
            keys[:, :, end - T:end], values[:, :, end - T:end] = k, v
        else:  # one new token per row, each in its own column
            rows = torch.arange(B, device=x.device)
            keys[rows, :, pos], values[rows, :, pos] = k[:, :, 0], v[:, :, 0]
        k, v = keys[:, :, :end], values[:, :, :end]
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

    def forward(self, x, cos, sin, cache, pos, end, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, pos, end, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c['vocab_size'], c['hidden_size'])
        self.layers = nn.ModuleList(Block(c) for _ in range(c['num_hidden_layers']))
        self.norm = nn.RMSNorm(c['hidden_size'], eps=c['rms_norm_eps'])

    def new_layer_cache(self, rows, columns):
        c, w = self.c, self.embed_tokens.weight
        shape = (rows, c['num_key_value_heads'], columns, c['head_dim'])
        return torch.zeros(shape, dtype=w.dtype, device=w.device), torch.zeros(shape, dtype=w.dtype, device=w.device)

    def new_cache(self, rows, columns):
        return [self.new_layer_cache(rows, columns) for _ in self.layers]

    def forward(self, ids, cache, lengths):
        """
        Logits for the token after the last one in each row of `ids`. `lengths` says how many tokens each row already has in
        the cache. Either pieces of prompts into rows of equal length, or one new token per row (lengths can differ).
        """
        B, T = ids.shape
        assert T == 1 or min(lengths) == max(lengths), 'pieces of prompts need rows of equal length'
        pos, end, mask = torch.tensor(lengths, device=ids.device), max(lengths) + T, None
        if T == 1 and min(lengths) != max(lengths):  # shorter rows must not look at the empty columns after them
            mask = (torch.arange(end, device=ids.device) <= pos[:, None])[:, None, None]
        positions = pos[:, None] + torch.arange(T, device=ids.device)
        if T > 1 and max(lengths) > 0:  # a later piece: each token sees everything before it, and itself
            mask = torch.arange(end, device=ids.device) <= positions[0][:, None]
        hs = self.c['head_dim']
        freqs = 1.0 / self.c['rope_theta'] ** (torch.arange(0, hs, 2, device=ids.device).float() / hs)
        angles = positions[:, None, :, None].float() * freqs
        angles = torch.cat((angles, angles), dim=-1)
        x = self.embed_tokens(ids)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        for layer, kv in zip(self.layers, cache):
            x = layer(x, cos, sin, kv, pos, end, mask)
        # input and output share one embedding table. Written this way round because x @ table.T makes a CPU copy the whole
        # table (0.6 GB) for every token
        return (self.embed_tokens.weight @ self.norm(x[:, -1]).T).T


def find(name):
    """A file of the model: from the folder MODEL_DIR if set (containers), otherwise from Hugging Face's cache."""
    folder = os.environ.get('MODEL_DIR')
    return os.path.join(folder, name) if folder else hf_hub_download(REPO, name)


def load(device=None, dtype=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    dtype = dtype or (torch.float32 if device == 'cpu' else torch.float16)
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(MEMORY_LIMIT_GB * 1e9 / torch.mps.recommended_max_memory())
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(MEMORY_LIMIT_GB * 1e9 / torch.cuda.get_device_properties(0).total_memory)
    config = json.load(open(find('config.json')))
    with torch.device('meta'):
        model = Qwen3(config)
    weights = load_file(find('model.safetensors'))
    weights = {k.removeprefix('model.'): v.to(dtype) for k, v in weights.items() if k != 'lm_head.weight'}
    model.load_state_dict(weights, assign=True)
    return model.to(device).eval(), Tokenizer.from_file(find('tokenizer.json'))
