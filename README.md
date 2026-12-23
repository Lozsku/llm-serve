# llm-serve

An LLM inference server built from scratch: an OpenAI-style streaming API with continuous batching and a prefix cache.
Same rule as [local-llm](https://github.com/Lozsku/local-llm): **change one thing, measure it, write down what I learn.**

**With the same memory on the same GPU, it reaches 48% of vLLM's speed when 192 people ask at once**, in about 650 lines of Python.

![192 people at once: llm-serve against vLLM](docs/media/cp6-race.gif)

**[Read the story](docs/blog.md)** · [the paper](paper/main.pdf) · [watch the 95-second tour](docs/media/cp8-tour.mp4) · [every experiment](JOURNAL.md)

| # | Checkpoint | Result |
|---|---|---|
| 0 | Naive server, one request at a time | 81 tokens/s at most; 6.5 s median wait at 2 requests/s |
| 1 | Streaming, in OpenAI's format | First words in 0.08 s instead of 1.1 s on a quiet server; no measurable API cost |
| 2 | Static batching, up to 8 at once | 85 → 106 tokens/s and half the median wait at 2 requests/s, but 48% of seats sit empty |
| 3 | **Continuous batching** | 106 → 191 tokens/s at 4 requests/s; median answer 12.6 → 4.5 s |
| 4 | Memory budget and a limit on the line | At 8 requests/s: first words within 2 s for 84 of 192 people instead of 15; the rest told at once to retry |
| 5 | Remember what was read, read long prompts in pieces | Shared instructions at 3 requests/s: first words 0.24 s to 0.06 s, longest pause 0.34 s to 0.11 s |
| 6 | Against vLLM on the same GPU (Kaggle T4) | Same memory, 192 people at once: 302 tokens/s against 628, **48% of vLLM**. It fits 1.44x more people and is 1.44x quicker per token |
| 7 | Container, Kubernetes, live dashboard, failures on purpose | Killed, frozen, flooded, given a broken version: the dashboard shows it in 2 to 6 s and the service recovers by itself in at most 32 s |
| 8 | Demo and write-up | [The story](docs/blog.md), [the tour](docs/media/cp8-tour.mp4) |

## Run it

```bash
uv sync                                                  # everything installs into this folder's .venv
uv run server.py                                         # any OpenAI client can use http://127.0.0.1:8000/v1
uv run -m bench.loadtest run experiments/my-run 1        # in a second terminal: 1 request per second
```

The first start downloads Qwen3-0.6B (about 1.5 GB).

## Find your way around

| Where | What |
|---|---|
| [`model.py`](model.py) | Qwen3 in plain PyTorch, and generation. **Start here** |
| [`engine.py`](engine.py) | The table: seats, and one more token for everyone per step. **Then here** |
| [`server.py`](server.py) | The API, and who sits down when. **Then here** |
| [`metrics.py`](metrics.py) | Live numbers for dashboards |
| [`checks/`](checks) | Is it correct? Against Hugging Face's model and OpenAI's client |
| [`bench/`](bench) | How fast is it? Load test, workload, cost tests |
| [`kaggle/`](kaggle) | One notebook: this server against vLLM on a Kaggle GPU |
| [`deploy/`](deploy) | Run it as a service: cluster, dashboard, alerts |
| [`experiments/`](experiments) | Raw results, one folder per run |
| [`JOURNAL.md`](JOURNAL.md) | Every experiment: prediction, result, lesson |
| [`paper/`](paper) | The write-up as a paper: `uv run paper/figures.py`, then `tectonic paper/main.tex` |
| [`docs/`](docs) | The story, the plan, documentary notes, charts and clips |
