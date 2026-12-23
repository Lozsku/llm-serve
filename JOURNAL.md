# Journal

What I tried, what I predicted, what happened, what I learned. One section per checkpoint.

## Checkpoint 0: The naive server (2026-12-23)

**Question:** how slow is a server that handles one request at a time, and how noisy are the timings?

**Checks before measuring** (`check_model.py`): our Qwen3 against Hugging Face's, 3 prompts × 24 tokens.
- CPU, fp32: same top token 72/72, largest logit difference 0.00007.
- Mac GPU, fp16 (how we serve it): same top token 72/72, largest difference 0.036.

**Smoke test:** one short request runs at about 90 tokens/s; a 441-token prompt takes 0.29 s to its first token.
The first request after starting is slower (0.14 s to first token instead of 0.016 s), so every run warms up first.

**The workload** (`workload.json`): 24 requests, 1,600 output tokens, mixed short and long prompts and answers, random
arrivals. The same requests are replayed at 0.5, 1 and 2 requests per second, 3 times each.

**Predictions, written before running** (from the smoke test speeds: about 20 s of GPU work for all 24):
- **0.5/s:** GPU busy about half the time. Median latency about 1 s, slowest about 3 s, 38 tokens/s.
- **1/s:** just under the limit (about 1.2/s). Median about 3 s, slowest about 6 s, 72 tokens/s.
- **2/s:** overloaded, so the line keeps growing. Median about 6 s, slowest about 11 s, 80 tokens/s.
- **Noise:** throughput within 3% between repeats; latency within 10%, worst near the limit.
- Under overload, most of the wait is standing in line, not generating.
