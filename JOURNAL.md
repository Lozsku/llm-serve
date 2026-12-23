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

**At a glance:** 2 requests per second is more than this server can handle, so people mostly wait in line.

![Each bar is one request: grey is waiting, amber is being served](docs/media/cp0-timeline.png)

![Average time per request at each load](docs/media/cp0-latency.png)

**Results** (average of 3 repeats; range in brackets; raw data in `experiments/cp0-naive/`, code `bf47ca6`):

| Load | Output tokens/s | Median latency | Slowest request | GPU busy | Share of latency spent in line |
|---|---|---|---|---|---|
| 0.5/s | 37.2 (37.1-37.2) | 1.14 s (1.13-1.16) | 2.3 s | 47% | 19% |
| 1/s | 71.5 (71.4-71.5) | 2.24 s (2.12-2.38) | 4.0 s | 88% | 61% |
| 2/s | **80.7** (79.5-82.3) | **6.5 s** (6.3-6.7) | 9.5 s | 100% | **86%** |

**Predictions:**

| Prediction | Result | Right? |
|---|---|---|
| 38 / 72 / 80 tokens/s | 37.2 / 71.5 / 80.7 | Yes |
| Median latency 1 / 3 / 6 s | 1.1 / 2.2 / 6.5 s | Mostly: 1/s was better than expected |
| Slowest 3 / 6 / 11 s | 2.3 / 4.0 / 9.5 s | No: too pessimistic every time |
| Throughput noise within 3% | Up to 3.4% (at 2/s) | Just missed |
| Latency noise within 10%, worst near the limit | 2% / 12% / 7% | Half: worst near the limit, but 12% |

**What I learned:**
- **The ceiling is about 81 tokens/s, however many people ask.** One request at a time means one token at a time.
- **Serving takes about 0.8 s at every load. Only the line grows.** So the fix is not a faster model, it's serving several
  requests together (checkpoints 2 and 3).
- **Near the limit, small timing changes become big waits.** That is why 1/s has the noisiest latency.
- **Noise floor:** from now on a difference counts only above about 5% for throughput and 15% for median latency.

**Limits of this test:** 24 requests is too few for a real 99th percentile (it is almost the slowest request), so
this checkpoint reports the slowest instead. Later comparisons need more requests. At 2/s the wait also depends on how long the test
lasts: a longer overload would mean a longer line.

**A version clash, solved by isolation:** the newest `tokenizers` (1.0.0) made the installer pick `transformers` 2.3.0,
years too old to know Qwen3. Pinned `tokenizers` to 0.23. Everything lives in this project's `.venv`.

The running server's own API page:

![The API page](docs/media/cp0-api-page.png)

**Checkpoint 0 done.** Next: checkpoint 1, streaming in OpenAI's format.

## Checkpoint 1: Streaming, in OpenAI's format (2026-12-23)

**Question:** what does the API layer cost, and what does streaming change for the person waiting?

**What was built:** `/v1/completions`, `/v1/chat/completions` and `/v1/models`. Answers can stream as they are written. Still one
request at a time, so any difference comes from the API. The model now runs on one dedicated thread, so two steps can never
overlap, even when someone hangs up mid-answer.

**Checks before measuring** (`check_api.py`, using OpenAI's official Python client): 11 of 11 pass.
- The chat format is exactly Qwen's official one; streamed text is identical to the unstreamed text.
- Emoji, Hindi and Chinese survive streaming. One emoji can be several tokens, so half a character must be held back.
- Prompts that are too long or empty are refused; hanging up mid-answer frees the server at once.

**Predictions, written before running:**
- **API cost** (`api_cost.py`, one 128-token answer, 12 times each way): calling the model directly takes about 1.4 s. The API adds
  about 0.2 ms per token, so about 2%, streamed or not. First text about 3 ms later than direct.
- **Quiet (0.5/s):** first text after about 0.08 s instead of a full answer after 1.1 s. Same throughput as checkpoint 0.
- **Overloaded (2/s):** throughput unchanged within the 5% noise. Streaming barely helps: first text still takes about 6 s,
  because the wait is the line, not the writing.

**At a glance:** the first words appear almost at once, but only if nobody is ahead of you.

![The same question answered all at once and streamed](docs/media/cp1-streaming.gif)

*(Two real requests, sent one after the other and replayed side by side at real speed. Sharper version:
[`cp1-streaming.mp4`](docs/media/cp1-streaming.mp4).)*

**API cost** (`experiments/cp1-api-cost/`, one 128-token answer, median of 12, range in brackets):

| Way | Total | First text |
|---|---|---|
| Calling the model directly | 1.447 s (1.433-1.472) | 16 ms |
| Through the API, all at once | 1.439 s (1.420-1.472) | 1,439 ms |
| Through the API, streamed | 1.441 s (1.423-1.453) | 16 ms |

![When the words arrive](docs/media/cp1-words.png)

**Under load** (`experiments/cp1-stream/`, same workload as checkpoint 0, average of 3 repeats):

| Load | Output tokens/s | Median first words | Median full answer |
|---|---|---|---|
| 0.5/s | 37.2 (checkpoint 0: 37.2) | **0.08 s** | 1.13 s |
| 2/s | 81.8 (checkpoint 0: 80.7, inside the noise) | **6.0 s** | 6.4 s |

![First words against full answer, quiet and overloaded](docs/media/cp1-first-words.png)

**Predictions:** quiet and overloaded were both right. The API cost was wrong: I predicted about 2%, and it is too small to
measure (all three ranges overlap).

**A wrong result, caught because it made no sense.** The first cost test said streaming through the server was 22 ms *faster*
than calling the model directly. The ways took turns in a fixed rotation, so streaming always ran right after another server
request, while the other two always followed a switch between two programs, which costs the GPU about 25 ms. Fixed by
shuffling the order and running a short untimed request first.

**What I learned:**
- **The API layer is free at this scale.** The model takes about 11 ms per token, and the API's work disappears next to it.
- **Streaming changes how it feels, not how fast it is.** Quiet: 15 times sooner to the first words. Overloaded: no help,
  because the wait is the line.
- **Taking turns is not enough for a fair test; the order matters too.**

**Tidied up:** checks are now in `checks/`, speed tests in `bench/`. `model.py` and `server.py` stay at the top.

**Checkpoint 1 done.** Next: checkpoint 2, answering several people at once.

## Checkpoint 2: Static batching (2026-12-23)

**Question:** how much faster is answering several people together, and who pays for it?

**How it works:** when the GPU is free, everyone waiting (up to 8) becomes one batch. Each step writes one more token for every
person in it. Short prompts get filler in front so all prompts end in the same place. New arrivals wait until the **whole**
batch is finished, even if some of its answers ended long ago and their seats are empty.

**Checks before measuring:**
- `check_batch.py`, 8 mixed prompts (34 to 435 tokens), each alone and then together: same top token 192/192 on CPU (largest
  logit difference 0.0001) and on the GPU (0.055).
- `check_api.py`: 12 people at once get exactly the answers they get alone (12/12); all earlier checks still pass.

**A longer test:** the workload grows from 24 to 64 requests (3,840 output tokens; the first 24 are the same). So checkpoint 2
re-measures "one at a time" instead of reusing the old numbers.

**Predictions, written before running:**
- **Each extra seat is cheap** (`bench/batch_size.py`): a step takes about 11 ms for 1, 14 ms for 4, 19 ms for 8, 30 ms for 16. So
  90 / 285 / 420 / 530 tokens/s.
- **One at a time, 2/s:** still about 82 tokens/s. The test is longer, so the line is too: median about 12 s.
- **Batches of 8, 2/s:** about 130 tokens/s and a median of about 4 s.
- **Batches of 8, 4/s:** the new ceiling, about 140 tokens/s. That is far below 420, because answers have mixed lengths and the
  whole batch waits for the longest: I expect **about half the seats to be empty** on average.

**At a glance:** batching cuts the typical wait in half, but almost half the seats sit empty.

![The same 64 requests, one at a time and in batches](docs/media/cp2-timeline.png)

![One real batch, seat by seat](docs/media/cp2-empty-seats.png)

**Results** (`experiments/cp2-static/`, code `c7b7862`, average of 3 repeats, which differ by at most 4%):

| Server | Load | Output tokens/s | Median full answer | Slowest | Median first words | Empty seats |
|---|---|---|---|---|---|---|
| One at a time | 2/s | 85 | 12.0 s | 19.0 s | 11.5 s | none |
| Batches of 8 | 2/s | **106** (+25%) | **6.2 s** | 12.2 s | 4.4 s | 48% |
| Batches of 8 | 4/s | 109 | 12.3 s | 22.6 s | 11.7 s | 49% |

**With every seat full** (`experiments/cp2-batch-size/`, equal prompts of about 110 tokens, no server):

| People in the batch | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Time per step | 10.8 ms | 15.6 ms | 17.0 ms | 19.7 ms | 24.5 ms |
| Tokens/s | 93 | 128 | 236 | 407 | 654 |

![Tokens per second by batch size](docs/media/cp2-batch-size.png)

**Predictions:**

| Prediction | Result | Right? |
|---|---|---|
| One at a time: 82 tokens/s, median 12 s | 85, 12.0 s | Yes |
| Batches of 8 at 2/s: 130 tokens/s, median 4 s | 106, 6.2 s | No: too optimistic |
| Ceiling at 4/s: 140 tokens/s | 109 | No |
| About half the seats empty | 48-49% | Yes |
| Step times 11 / 14 / 19 / 30 ms for 1 / 4 / 8 / 16 | 10.8 / 17.0 / 19.7 / 24.5 ms | Close for 1 and 8 |

**Why was the ceiling lower than predicted?** Under load a step took about 30 ms, not 20. `experiments/cp2-step-cost/step_cost.py` changed one thing at
a time, always 8 people:

| Batch of 8 | First token | Each step |
|---|---|---|
| Short prompts (110 tokens) | 112 ms | 19.8 ms |
| Long prompts (about 440) | 449 ms | 30.5 ms |
| Long prompts, plus a mask for filler | 492 ms | 30.5 ms |
| Mixed prompts with filler | 493 ms | 30.5 ms |

So the mask costs almost nothing, but **length does, and filler makes everyone as long as the longest prompt**. In the load test,
57% of the prompt space was filler.

**What I learned:**
- **Batching is a big win that static batching mostly wastes.** Eight full seats give 407 tokens/s on short prompts; real mixed traffic got 109.
- **Three kinds of waste:** seats left empty by short answers (about half), filler that makes short prompts cost as much as long
  ones, and newcomers waiting for a whole batch to end.
- **Each person's words arrive more slowly:** about 34 tokens/s instead of 93. Six of the 64 requests finished later than they would
  have one at a time. Most people still win, because the line moves faster.
- **My prediction failed because the speed came from a test with short prompts.** Benchmarks need realistic lengths.

**Checkpoint 2 done.** Next: checkpoint 3, continuous batching, which fills a seat the moment it is free.

## Checkpoint 3: Continuous batching (2026-12-23)

**Question:** how much is it worth to fill a seat the moment it is free?

**How it works** (`engine.py`): a table with 8 seats. Every step writes one more token for everyone seated. Between steps,
finished answers leave and the next people in line sit down. Each seat keeps its own length, so there is no filler. A
newcomer's whole prompt is read in one go, and everyone else pauses while that happens.

**A fair comparison:** `server.py 8 static` uses the same engine but lets nobody sit down until the table is empty. The two differ
only in *when* people may sit down. The checkpoint 2 numbers came from an older engine, so static is measured again.

**A limit:** the KV cache is reserved up front (1.9 GB), so with 8 seats each conversation can be at most 2,048 tokens. Checkpoint 4
looks at memory properly.

**Checks before measuring:**
- `check_batch.py`: 16 mixed prompts share 4 seats, with people joining, leaving and being moved between seats. In fp32 on the CPU all
  16 answers are identical to being alone.
- In fp16 on the GPU, 13 of 16 are identical. The other 3 split where the top two choices were 0.016 to 0.031 apart. fp16 can only
  represent steps of about 0.016 at that size, so those were ties that rounding decided. **The same question can get a slightly
  different answer depending on who else is at the table.**
- `check_api.py`: all 12 checks pass in both modes.

**Predictions, written before running:**
- **2/s:** continuous keeps up with the arrivals: about 130 tokens/s, median full answer about 2 s (static: about 6 s).
- **4/s:** continuous reaches about 190 tokens/s, median about 5 s (static: about 115 tokens/s and 12 s).
- **Seats:** static about half empty; continuous over 90% full while there is a line.
- **The price:** a newcomer's prompt makes everyone pause. The longest pause in a typical answer is about 0.1 s, against 0.03 s for static.

**At a glance:** the same model, the same laptop, the same 8 seats. Filling them the moment they are free nearly doubles the speed.

![14 people, 8 seats: static against continuous batching](docs/media/cp3-seats.gif)

*(Real runs replayed at real speed: everyone is done after 3.7 s instead of 6.4 s. Sharper version:
[`cp3-seats.mp4`](docs/media/cp3-seats.mp4).)*

![Static against continuous batching](docs/media/cp3-compare.png)

**Results** (`experiments/cp3-continuous/`, code `1d4cfb4`, average of 2 repeats):

| Load | Batching | Output tokens/s | Median full answer | Slowest | Median first words | Typical longest pause |
|---|---|---|---|---|---|---|
| 2/s | static | 107 | 5.9 s | 12.0 s | 3.8 s | 0.11 s |
| 2/s | **continuous** | **138** | **1.0 s** | 3.7 s | **0.04 s** | 0.07 s |
| 4/s | static | 106 | 12.6 s | 23.9 s | 10.1 s | 0.13 s |
| 4/s | **continuous** | **191** | **4.5 s** | 8.7 s | 2.4 s | 0.10 s |

![The same 64 requests at 4 per second](docs/media/cp3-timeline.png)

At 2/s, 138 tokens/s is not the limit: it is all anyone asked for. The line never forms.

**Predictions:**

| Prediction | Result | Right? |
|---|---|---|
| 2/s: 130 tokens/s, median 2 s | 138, 1.0 s | Better than predicted |
| 4/s: 190 tokens/s, median 5 s | 191, 4.5 s | Yes |
| Static: 6 s and 12 s | 5.9 s and 12.6 s | Yes |
| Seats over 90% full while there is a line | 98% (static: 44%) | Yes |
| Longest pause: 0.1 s, against 0.03 s for static | 0.10 s against 0.13 s | Half: static pauses are longer, because 8 people sit down at once |

**What I learned:**
- **When people may sit down matters more than anything so far:** 1.8 times the tokens per second at 4/s from one scheduling rule.
- **Removing the filler alone gained nothing measurable** (static: 109 tokens/s with filler, 106 without). A step still costs as much as
  the longest conversation at the table.
- **Not everyone wins:** 3 of 64 requests at 2/s and 4 of 64 at 4/s finished later than with static batching. With more seats in use,
  each person's words come a little slower (27 tokens/s against 30 at 4/s).
- **Noise:** the second round at 4/s was 5 to 8% slower, probably heat. The effect here is ten times bigger.

**Checkpoint 3 done.** Next: checkpoint 4, what happens when far too many people come.

## Checkpoint 4: Surviving a flood (2026-12-23)

**Question:** when far more people come than the server can handle, does it slow down, refuse, or crash?

**Three changes:**
1. **Memory is a shared budget** (1.9 GB) instead of 8 fixed seats. The table is as long as the longest conversation needs and has as many
   seats as then fit: 32 short conversations, 21 of the workload's size, or 4 of the longest (4,096 tokens, up from 2,048).
2. **The line has a limit** (8 people). After that, the answer is an immediate "busy, try again in 2 seconds" (HTTP 503).
3. **Hanging up frees your place**, seated or in line, even when not streaming.

**Checks before measuring:**
- `check_batch.py`: the table grows and shrinks with people sitting at it. CPU: 16/16 answers identical to being alone. GPU: 14/16, the
  other two at near ties (0.016 and 0.031 apart), as in checkpoint 3.
- `check_flood.py`: 200 people at once get answers or "try again", nothing else. The largest conversations allowed mix with small ones
  and stay inside the memory cap (peak 5.0 GB for the whole program). 20 people hanging up leave nothing behind. Afterwards the server gives the same answer as before.
- `check_api.py`: 12/12, with a client that retries when told to.

**How success is measured:** tokens per second can look great while everyone suffers. So this checkpoint also counts people whose
first words come **within 2 seconds**.

**Predictions, written before running** (8/s is about 2.5 times what 8 seats can handle; 192 requests):

| Server | Load | Tokens/s | Median first words | In time |
|---|---|---|---|---|
| 8 seats, no limit | 8/s | 190 | 17 s | 15% |
| Memory budget, no limit | 8/s | 260 | 9 s | 25% |
| Memory budget, line of 8 | 8/s | 250 | 1.5 s (40% refused) | 55% |

At 4/s the budget alone should make the line disappear: median full answer 3 s instead of 4.5 s.

**At a glance:** without a limit, almost everyone waits too long. With one, people get an answer in time or an honest "try again".

![192 people, with and without a limit on the line](docs/media/cp4-flood.gif)

*(Each square is one person, drawn from the real results at 4x speed. Sharper version: [`cp4-flood.mp4`](docs/media/cp4-flood.mp4).)*

![Waiting time by when people came](docs/media/cp4-waiting.png)

![What happened to all 192 people](docs/media/cp4-outcomes.png)

**Results** (`experiments/cp4-flood/`, code `42b1d75`, average of 2 repeats):

| Server | Load | Tokens/s | Median first words | Longest wait for them | In time (2 s) | Refused |
|---|---|---|---|---|---|---|
| 8 seats, no limit | 4/s | 199 | 2.0 s | 4.0 s | 32 of 64 | 0 |
| **Memory budget**, no limit | 4/s | 228 | **0.06 s** | 0.13 s | **64 of 64** | 0 |
| 8 seats, no limit | 8/s | 210 | 16.9 s | 32.3 s | 15 of 192 (8%) | 0 |
| Memory budget, no limit | 8/s | **264** | 8.6 s | 19.2 s | 36 of 192 (19%) | 0 |
| Memory budget, **line of 8** | 8/s | 257 | **1.5 s** | **2.7 s** | **84 of 192 (44%)** | 82, each told within 3 ms |

**Predictions:**

| Prediction | Result | Right? |
|---|---|---|
| 8/s: 190 / 260 / 250 tokens/s | 210 / 264 / 257 | Yes, within 10% |
| Median first words 17 / 9 / 1.5 s | 16.9 / 8.6 / 1.5 s | Yes |
| In time: 15% / 25% / 55% | 8% / 19% / 44% | Too optimistic each time |
| 40% refused | 43% | Yes |
| 4/s: no line, median full answer 3 s | No line, 2.3 s | Yes, better |

**What I learned:**
- **Without a limit, a flood never ends for the people in it.** Each newcomer waits longer than the one before, and at the end 81 to 92% have
  waited too long. The server looks busy and healthy while nearly everyone is unhappy.
- **Saying no costs almost nothing** (257 against 264 tokens/s, inside the noise) and more than doubles the people served in time.
- **A memory budget beats fixed seats:** the same 1.9 GB holds 21 of these conversations instead of 8, for 25% more tokens per second.
- **More seats means slower words:** 13 tokens/s per person instead of 27. That is still faster than most people read, but it is the price.
- **The pauses are growing:** with more people joining, the typical longest pause went from 0.09 to 0.14 s. Checkpoint 5 looks at that.

**Not solved:** strict order of arrival means one huge conversation at the front can hold up small ones that would fit.

**Checkpoint 4 done.** Next: checkpoint 5, not reading the same thing twice.

## Checkpoint 5: Never read the same thing twice (2026-12-23)

**Question:** chatbots start every conversation with the same long instructions. What does it cost to read them again for everyone?

**Two changes, measured separately:**
1. **Remembering (prefix cache).** After reading a prompt, keep its keys and values (up to 4,096 tokens, 0.5 GB). A newcomer whose prompt
   starts the same way gets a copy, and only the new part is read. The least recently used is forgotten first.
2. **Reading in pieces (chunked prefill).** At most 128 prompt tokens are read between two steps, so the others keep writing meanwhile.

**New test requests** (`bench/shared.json`): 64 people talk to 3 chatbots. Each prompt is about 850 tokens, and only the last 15 or so are new.

**Checks before measuring:**
- `check_batch.py`: 21 prompts, read 50 tokens at a time while others write, 1,913 tokens remembered instead of read. CPU: 21/21 answers
  identical to being alone. GPU: 19/21, the other two at the same near ties as in checkpoint 4.
- `check_model.py` on the GPU 72/72, `check_flood.py` passes (peak 5.0 GB), `check_api.py` 12/12.

**A trap avoided:** the load test warms the server up with its first three requests, which would have filled the memory before the clock
started. The warm-up now begins with different text.

**One look before predicting:** the old behaviour only, at 2/s: 106 tokens/s, first words 0.14 s, typical longest pause 0.29 s.

**Predictions, written before the runs:**

| Server | Requests | Tokens/s | Median first words | Typical longest pause |
|---|---|---|---|---|
| Neither | shared, 3/s | 115 | 4 s | 0.35 s |
| Pieces only | shared, 3/s | 110 | 4.5 s | 0.12 s |
| Remembering only | shared, 3/s | 165 | 0.06 s | 0.13 s |
| Both | shared, 3/s | 165 | 0.06 s | 0.10 s |
| Neither, then both | mixed, 4/s (control) | 228, no change | 0.06 s, no change | 0.13 s, then 0.10 s |

**A follow-up, before the write-up:** reading 128 tokens at a time turned out to be harmful (results below). So one more question: is 512
better? **Predictions:** shared at 3/s without remembering: first words 0.5 s, pause 0.25 s, 118 tokens/s. Mixed at 4/s with
remembering: first words 0.07 s, the same as reading in one go.

**At a glance:** 8 people ask about the same 1,700-token handbook at once. Read again for everyone, the last one waits 4 s. Remembered, 0.26 s.

![8 people, with and without the prefix store](docs/media/cp5-remember.gif)

*(A real run at real speed, both sides reading 512 tokens at a time. One earlier visitor asked before the clock started, so the right side already
knew the handbook. All 8 answers are the same on both sides. Sharper version: [`cp5-remember.mp4`](docs/media/cp5-remember.mp4).)*

![Each change on its own](docs/media/cp5-prefix.png)

**Results** (`experiments/cp5-prefix/`, code `b62a67a`, average of 2 repeats):

| Requests | Server | Tokens/s | Median first words | Median full answer | Typical longest pause |
|---|---|---|---|---|---|
| shared, 3/s | Neither | 123 | 0.24 s | 6.9 s | 0.34 s |
| shared, 3/s | Pieces of 128 | 98 | **5.3 s** | 10.5 s | 0.11 s |
| shared, 3/s | Pieces of 512 | 120 | 0.52 s | 7.2 s | 0.17 s |
| shared, 3/s | **Remembering** | **142** | **0.06 s** | **3.7 s** | **0.11 s** |
| shared, 3/s | Remembering + pieces of 128 | 141 | 0.06 s | 3.8 s | 0.11 s |
| mixed, 4/s (control) | Neither | 216 | 0.07 s | 2.8 s | 0.18 s |
| mixed, 4/s (control) | Remembering + pieces of 128 | 208 | **0.51 s** | 3.7 s | 0.13 s |
| mixed, 4/s (control) | **Remembering + pieces of 512** (the new default) | 220 | 0.09 s | 2.8 s | 0.15 s |

**Predictions:**

| Prediction | Result | Right? |
|---|---|---|
| Remembering: first words 0.06 s | 0.06 s | Yes |
| Remembering: 165 tokens/s | 142 | Too high: the people who come decide the speed, and there were not enough of them |
| Neither: first words 4 s | 0.24 s (but the slowest 6.5 s) | No: half the people still found a free seat |
| Pieces of 128 cost little (110 tokens/s, 4.5 s) | 98 tokens/s, 5.3 s, against 0.24 s without | Right about the number, wrong about the comparison: I had expected 4 s without pieces |
| Control unchanged | First words 0.07 to 0.51 s with pieces of 128 | **No.** This is why there is a control |
| Pieces of 512: 0.5 s, 0.25 s pause, 118 tokens/s; no harm to mixed requests | 0.52 s, 0.17 s, 120; no harm beyond the noise | Yes |

**What I learned:**
- **Remembering is nearly free and helps everything at once:** 96% of all prompt tokens were copied instead of read. First words come 4 times
  sooner, answers finish in about half the time, and the pauses shrink too, because there is hardly anything left to read.
- **Reading in pieces is a trade, not a gift.** Small pieces protect the people writing and starve the people arriving. At 128 tokens per
  step, an 850-token prompt needs 7 steps, and only one prompt is read at a time, so a line forms behind it.
- **512 is the middle:** pauses half as long as without pieces, for the same speed. It matters when a long prompt is new.
- **A default needs a control.** I had set 128 as the default. The shared requests looked fine with it (remembering hid the harm); the mixed ones did not.

**A mistake caught:** the first clip was recorded with pieces of 128 on both sides, which made the left side look worse (7.6 s) than a sensible
server is (4.05 s). Recorded again with 512.

**Not solved:** only one prompt is read at a time, and the store keeps whole prompts, so two long prompts with the same start are kept twice. vLLM
shares memory in small blocks instead. Checkpoint 6 shows what that is worth.

**Checkpoint 5 done.** With the new default, `check_flood.py` passes and `check_api.py` 12/12. Next: checkpoint 6, against vLLM on a Kaggle GPU.

## Checkpoint 7: Running it like a real service (started 2026-12-23, before checkpoint 6)

**Question:** when something breaks, can the dashboards show what broke, and does the service recover by itself?

**Step 1, the server tells how it is doing** (`metrics.py`, about 50 lines, no new dependency):
- `GET /health`: fine when idle or busy, not fine when there is work and nothing has moved for 60 seconds.
- `GET /metrics`: requests by result, tokens, tokens remembered, people seated and waiting, memory reserved, and how long first words, answers and
  steps take, in the format Prometheus reads.
- **Check** (`checks/check_metrics.py`): 100 people at once, one too long request and one person hanging up. Every counter matches what the clients
  saw (19 answered, 84 refused, 1 too long, 1 gone, 3,020 prompt tokens, 2,850 of them remembered). `check_flood.py` passes, `check_api.py` 12/12.

**Step 2, in a cluster** (`Dockerfile`, `deploy/`): the server in a container, Prometheus and Grafana, all in a one-machine Kubernetes cluster (k3d) on
the Mac. It runs on the processor, about 10 tokens/s for one person: this checkpoint is about recovering, not speed.

**The first failure was not planned.** 100 people at once made the server use more memory than allowed (3.5 GB). Kubernetes killed it and started a
new one. It was no leak: memory levelled off at 4.0 GB. The last step of the model, `x @ table.T`, copied the whole word table (0.6 GB) for every
token on a CPU. Written the other way round, `(table @ x.T).T`, the peak is 3.4 GB, and that step is 1.7 to 3.7 times faster on the CPU. Answers unchanged: `check_model.py`
72/72 on CPU and GPU, `check_batch.py` on the GPU 19/21 as before.

**A mistake that touched something else:** I restarted Colima to change a setting. Another project had containers running in it, and they were stopped
too. Now `deploy/down.sh` only stops our own cluster.

**Step 3, break it on purpose** (`bench/failures.py`): one visitor per second for 220 seconds, and four failures. **Predictions, written before running:**

| Failure | The dashboard says | After | All well again after |
|---|---|---|---|
| Crash (the program is killed) | Server down | 2 s | 10 s |
| Hang (the web server answers, the model does not) | Model stuck, then Server down | 6 s | 40 s |
| Flood (20 extra people per second for 15 s) | Too many people | 3 s | 20 s |
| Bad release (a version that cannot start) | nothing: the old version keeps working | - | no visitor notices |

**At a glance:** four failures, one visitor per second. Red squares got no answer, orange ones were told to try again.

![A server broken four times](docs/media/cp7-failures.gif)

*(Drawn from the real results at 10x speed. Sharper version: [`cp7-failures.mp4`](docs/media/cp7-failures.mp4).)*

**The real dashboard for the same 220 seconds:**

![The Grafana dashboard during the failures](docs/media/cp7-dashboard.png)

**Results** (`experiments/cp7-failures/`, one run, on the CPU):

| Failure | The dashboard said | After | Visitors who got no answer | Told to try again | Answered again after |
|---|---|---|---|---|---|
| Crash | Server down | 2 s | 6 | 0 | 7 s |
| Hang | Model stuck, then Too many people, then Server down | 6 s | 22 | 9 | 32 s |
| Flood | Too many people | 2 s | 0 | 14 | 20 s |
| Bad release | nothing | - | **0** | 0 | nobody noticed; Helm went back to the old version after 27 s |

**Predictions:**

| Prediction | Result | Right? |
|---|---|---|
| Crash: alert after 2 s, well after 10 s | 2 s, 7 s | Yes, a little better |
| Hang: Model stuck after 6 s, well after 40 s | 6 s, 32 s | Yes, a little better |
| Hang: only "Model stuck" and "Server down" | "Too many people" as well | **No**, see below |
| Flood: alert after 3 s, well after 20 s | 2 s, 20 s | Yes |
| Bad release: no alert, no visitor notices | the same | Yes |

**What I learned:**
- **A hang is worse than a crash.** A dead program is noticed at once. A frozen one still looks alive: 31 visitors were lost or turned away instead
  of 6. Only the check "is there work, and is it moving?" found it. "Does the web server answer?" would have said yes forever.
- **Most of the 32 seconds is patience:** 15 s before calling it stuck, then three failed checks in a row. Shorter would recover sooner, but could restart a
  server that is only slow. That is a choice, not a bug.
- **One failure can set off a second alarm.** While the model was stuck, the line filled up, so "Too many people" lit up too. It was a symptom.
  The first alarm was the cause. The dashboard shows them in time order, which is what makes that visible.
- **A broken version is harmless if the old one keeps working until the new one is ready.**

**Not tested:** more than one server at a time (the memory does not allow two models), a full disk or a lost machine, and each failure happened only once, so the
times are examples, not averages. "Broken answers" was never set off. The Mac was also in use for other work, which can stretch the times by seconds.

**Checkpoint 7 done.** Next: checkpoint 6 on Kaggle.

## Checkpoint 6: Against vLLM (2026-12-23)

**Question:** on the same GPU, how close does this small server get to vLLM, and where does the difference come from?

**The notebook** (`kaggle/llm-serve-vs-vllm.ipynb`, written by `kaggle/build.py` from the files in this folder) checks the GPU, installs both servers
in separate environments with the same PyTorch, checks our answers against Hugging Face's, runs the race (`bench/compare.py`) and packs the results.

**Four servers, one at a time, each twice, the second time in the opposite order:**

| Name | What |
|---|---|
| ours | 32 seats, 16,384 cells for conversations, 4,096 for remembered text |
| vllm-equal | the same total memory (2.3 GB) and at most 32 people at once |
| vllm-eager | the same, with nothing compiled: no `torch.compile` and no recorded GPU programs (CUDA graphs) |
| vllm-default | as people really use it: most of the GPU's memory |

**Five tests for each:** one person alone, mixed requests at 4/s, 192 at once, shared instructions at 4/s, 64 of those at once. How busy the GPU is gets
recorded too: a GPU that waits for our Python would explain part of the gap.

**Kept fair:** the same 16-bit numbers, always the most likely token, every run's prompts start differently so nothing is remembered from the run before.

**Rehearsed on the Mac** with the files taken out of the notebook and a second copy of our server playing vLLM: everything runs, and a server that cannot
start is reported and skipped. vLLM itself can only be tested on Kaggle.

**Predictions, written before the first run on Kaggle** (tokens per second):

| Test | ours | vllm-equal | vllm-eager | vllm-default |
|---|---|---|---|---|
| One person alone | 45 | 120 | 60 | 120 |
| 192 at once | 500 | 1,800 | 1,400 | 2,500 |
| 64 at once, shared instructions | 300 | 1,500 | 1,200 | 1,800 |

At 4/s both should keep up, with first words in under 0.1 s. I expect about a quarter to a third of vLLM's speed when it is full.

**At a glance:** 192 people ask at the same moment. Red is waiting, yellow is being answered, green is done.

![llm-serve against vLLM, 192 people at once](docs/media/cp6-race.gif)

*(Drawn from the real results, first round, at 3x speed. Sharper version: [`cp6-race.mp4`](docs/media/cp6-race.mp4).)*

![Tokens per second, four servers](docs/media/cp6-speed.png)

**Checks on the Kaggle GPU:** `check_model.py` 72 of 72 tokens the same as Hugging Face's model. `check_batch.py` 20 of 21; the other answer changes at a near tie
(0.016 apart), the kind seen before. All four servers gave the same 8 sample answers, word for word.

**Results** (`experiments/cp6-vllm/`, tokens per second, first / second round; no request failed or was refused):

| Test | ours | vllm-equal | vllm-eager | vllm-default |
|---|---|---|---|---|
| One person alone | 39 / 38 | 120 / 122 | 26 / 27 | 119 / 121 |
| Mixed, 4 per second | 232 / 229 | 277 / 277 | 220 / 220 | 276 / 277 |
| 192 at once | 299 / 304 | 622 / 635 | 536 / 560 | 739 / 746 |
| Shared instructions, 4 per second | 177 / 176 | 220 / 219 | 189 / 189 | 220 / 219 |
| 64 at once, shared instructions | 197 / 195 | 327 / 322 | 294 / 292 | 348 / 347 |
| Typical wait for the first words, 192 at once | 16.2 / 16.3 s | 7.2 / 6.9 s | 7.1 / 7.0 s | 2.6 / 2.5 s |
| Ready after starting (first round) | 13 s | 148 s | 87 s | 139 s |

**With the same memory, this server reaches 48% of vLLM's speed when full, and 32% for one person alone.** Against vLLM with all the memory it is 41% when full.

**Predictions:**

| Prediction | Result | Right? |
|---|---|---|
| Alone: 45 / 120 / 60 / 120 | 38 / 121 / 27 / 120 | vLLM yes; ours a little lower; eager **less than half** of what I expected |
| 192 at once: 500 / 1,800 / 1,400 / 2,500 | 302 / 628 / 548 / 743 | **No**, much too high for everyone |
| 64 at once, shared: 300 / 1,500 / 1,200 / 1,800 | 196 / 325 / 293 / 347 | **No**, much too high for everyone |
| A quarter to a third of vLLM when full | about half | **No**, better than expected |
| At 4/s both keep up, first words under 0.1 s | first words 0.06 to 0.07 s for ours, 0.05 to 0.08 s for vllm-equal | Yes, but our answers take 2 to 3.4 s where vLLM needs 0.5 to 1.1 s |

**Where the gap comes from, when full with the same memory:**

![People at once, times speed per token](docs/media/cp6-why.png)

vLLM is 2.1 times faster, and that is two equal halves: 1.44 times more people at once, and 1.44 times less time per token for each of them.
- **People at once: 19 against 28.** Our table gives everyone as many cells as the longest conversation needs. vLLM hands out memory in small blocks,
  as each person needs them, and reaches its limit of 32. This is the cost of the simple table from checkpoint 4, now with a number.
- **Time per token: 64 ms against 45 ms.** That includes the moments when everybody waits for a newcomer's prompt to be read. I did not measure how much is that and how much is the model itself.

**What I learned:**
- **For one person, compiling is everything.** With nothing compiled, vLLM falls from 121 to 27 tokens/s, slower than our 38. When full it only
  falls from 628 to 548: with many people, each step has enough work for the GPU to matter more than the overhead.
- **The GPU is mostly idle for one person:** 37% busy with ours, 29% with eager vLLM, 84 to 92% with compiled vLLM. That fits a GPU waiting for
  Python to send the next small job. I have not proven it with a profiler.
- **More memory buys shorter lines more than speed.** vLLM with five times the conversation memory is 18% faster when full, but the first words come after 2.5 s instead of 7.
  The price: each answer is written three times slower (about 123 ms per token against 45).

**Not fair in every way:** vLLM starts 6 to 11 times slower than ours because it prepares all this, and it supports hundreds of models. The equal-memory test holds the
conversation memory equal, not the total: the GPU showed 3.9 to 4.9 GB for ours and 3.8 to 4.0 GB for vLLM. Only one small model, on one old GPU.

**A mistake in the plan:** I described `--enforce-eager` as "without recorded GPU programs". vLLM's log says it also turns off `torch.compile`, so the
two cannot be told apart here.

**If I continued:** memory in blocks first (up to 1.44x when full), then compiled steps (the most for a single person).

**Checkpoint 6 done.** Next: checkpoint 8, the demo and the write-up.

## Checkpoint 8: Demo and write-up (2026-12-23)

**Made:** a tour of the whole project in 95 seconds ([`cp8-tour.mp4`](docs/media/cp8-tour.mp4)) and the story in one page ([`docs/blog.md`](docs/blog.md)).

**Checked again on the finished code, on the Mac:** `check_model.py` 72 of 72, `check_batch.py` 19 of 21 as before (the other two at near ties,
0.016 and 0.031 apart), and `check_api.py`, `check_flood.py` and `check_metrics.py` all pass.

**A mistake caught:** the card before the flood clip first said "84 instead of 15", but the clip compares 84 with 36 (both averages). 15 is the older server
with fixed seats. The card now says 36. The clip itself shows one round (93 against 37).

**A possible contribution to vLLM:** with `--dtype half`, vLLM 0.35.0 printed the same "Attempted to load weight" warning 171 times in one start, after already
saying once that it casts the model to 16-bit floats. Nothing has been sent to them.

**Checkpoint 8 done.** That was the last one in the plan.

## The paper (2026-12-23)

**Made:** [`paper/main.pdf`](paper/main.pdf), all checkpoints in one arXiv-style report. `paper/figures.py` draws every figure from the saved results.

**Every number was computed again from `experiments/`.** The journal's tables agree. Two things the journal had not said:
- **Why only about 19 people fit against vLLM's 28:** a mixed request needs 248 cells on average, but the table gives everyone 768, because the longest needs 573
  and lengths are rounded up to 256. About two thirds of the reserved memory is never used.
- **One prediction was not committed before its run.** Pieces of 512 (checkpoint 5) was written down first, but committed together with its result.

**The warning from checkpoint 8 became a contribution:** [vllm-project/vllm#77265](https://github.com/vllm-project/vllm/pull/77265), open and waiting for review.
