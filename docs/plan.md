# The plan

**Goal:** serve many users at once from one GPU, and measure what each serving idea is worth.

## The loop (same as local-llm)

1. **Question:** pick one thing to change.
2. **Build:** the smallest code that tests it.
3. **Check:** prove it is correct before timing it.
4. **Commit:** so every result has its exact code.
5. **Predict:** write the expected numbers in `JOURNAL.md` before running.
6. **Run:** same workload, same seeds, repeated to know the noise. Results go in `experiments/<name>/`.
7. **Journal:** result vs prediction, surprises, mistakes, lessons. Update `docs/documentary.md` and charts.
8. **Next:** keep the winner, commit locally, go to the next checkpoint. Push only when told to.

## Checkpoints

| # | Build | Question | Where |
|---|---|---|---|
| 0 | Load Qwen3-0.6B in PyTorch, one request at a time; load generator; noise floor | How slow is the naive server, and how noisy are the timings? | Mac |
| 1 | Streaming API in OpenAI's format | What does the API layer cost? | Mac |
| 2 | Static batching | How much throughput, and how long do short requests wait for long ones? | Mac |
| 3 | **Continuous batching** | How much better than static at p50/p99? | Mac |
| 4 | KV memory budget, bounded queue, cancellation | What happens at 2x overload: slow down, reject or crash? | Mac |
| 5 | **Prefix cache**, chunked prefill | How much time to first token does a shared system prompt save? | Mac |
| 6 | Run on an NVIDIA GPU, compare with vLLM on the same GPU | How far behind vLLM, and why? | Cloud |
| 7 | Docker, Helm, Prometheus, Grafana, injected failures | Can the dashboards show what broke? | Mac (CPU container) |
| 8 | Demo, write-up, resume bullets; look for a useful vLLM or SGLang PR | | Mac |

## Rules

- **Correctness first:** greedy output of a batched request is compared with the same request run alone. Tiny numeric
  differences between batch sizes can flip a near-tie, so mismatches are checked at the logits, not ignored.
- **Fixed workload:** the same saved prompts, output lengths and arrival times for every version.
- **Metrics:** requests/s, output tokens/s, time to first token, time per token, p50/p99, peak memory.
- **Noise first:** repeat the baseline; differences inside the spread don't count.
- **Heat:** short runs with cool-downs. The Air has no fan. Absolute speeds come from the cloud GPU; Mac runs are for ratios.
- **Memory:** hard cap on every GPU job, one job at a time, announce long runs first (an uncapped script froze the Mac in local-llm).
- **Simple code:** a few flat files, settings at the top, no tool added before its checkpoint.

## Tools

| Need | Tool |
|---|---|
| Model and engine | Python 3.12, `uv`, PyTorch (Metal on the Mac, CUDA in the cloud) |
| API | FastAPI, uvicorn |
| Load tests | Our own small asyncio script |
| Charts | matplotlib |
| Checkpoint 7 only | Docker (OrbStack), k3d, Helm, Prometheus, Grafana |

Main model: Qwen3-0.6B. The 31M local-llm model was trained on 128-token windows, too short for realistic
prompts, so it is only an optional extra at the end.

## Compute

- No training, so far lighter than local-llm. Checkpoints 0-5, 7 and 8 fit on the MacBook Air (M5, 16 GB).
- Checkpoint 6 needs one rented 24 GB NVIDIA GPU for a planned 5-10 hours. At about $0.34-0.89/hour for an
  RTX 4090 (December 2026, check before renting) that is under $10, plus a little storage. Ask before spending; shut it down after.
- k3d on a Mac can't use the Mac's GPU, so checkpoint 7 tests operations on CPU, not speed.
