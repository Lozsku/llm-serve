# llm-serve

An LLM inference server built from scratch: an OpenAI-style streaming API with continuous batching and a prefix cache.
Same rule as [local-llm](https://github.com/Lozsku/local-llm): **change one thing, measure it, write down what I learn.**

![Requests waiting in line at the naive server](docs/media/cp0-timeline.png)

| # | Checkpoint | Result |
|---|---|---|
| 0 | Naive server, one request at a time | 81 tokens/s at most; 6.5 s median wait at 2 requests/s |
| 1-8 | Streaming, batching, prefix cache, vLLM comparison, operations | [planned](docs/plan.md) |

## Run it

```bash
uv sync                                            # everything installs into this folder's .venv
uv run server.py                                   # http://127.0.0.1:8000/docs
uv run loadtest.py run experiments/my-run 1        # in a second terminal: 1 request per second
```

The first start downloads Qwen3-0.6B (about 1.5 GB). Details are in the [journal](JOURNAL.md).
