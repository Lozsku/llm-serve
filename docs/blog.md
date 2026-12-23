# Half the Speed of vLLM in 650 Lines: What Each Serving Idea Is Worth

*An LLM server built from scratch, one idea at a time, with a written prediction before every experiment.*

---

Tools like vLLM serve language models to many people at once, and they are fast. But why? Which of their ideas matter, and how much? I built a small server
from nothing, added one idea at a time, and measured each one. Then I raced it against vLLM on the same GPU.

The model is Qwen3-0.6B, written in plain PyTorch. The server speaks OpenAI's format. The whole thing is about 650 lines in four files.
Checkpoints 0 to 5 ran on a MacBook Air, the race on a free Kaggle GPU (Tesla T4).

![192 people at once: llm-serve against vLLM](media/cp6-race.gif)

| Step | Idea | What it was worth |
|---|---|---|
| 0 | One person at a time | 81 tokens/s at most. At 2 requests per second, 86% of the time was spent in line |
| 1 | Streaming | First words after 0.08 s instead of 1.1 s, on a quiet server |
| 2 | Static batching | 85 to 106 tokens/s, but 48% of the seats sit empty |
| 3 | **Continuous batching** | 106 to 191 tokens/s, median answer 12.6 to 4.5 s |
| 4 | Memory budget and a limit on the line | In a flood, 84 of 192 people get their first words within 2 s instead of 15 |
| 5 | Prefix cache | Shared instructions: first words after 0.06 s instead of 0.24 s |
| 6 | The race | 302 tokens/s against vLLM's 628, with the same memory |
| 7 | Failures on purpose | Killed, frozen, flooded, given a broken version: back by itself in at most 32 s |

## The biggest win is a scheduling rule

With static batching, eight people sit down together and nobody else may sit until the last one is done. Continuous batching changes one rule: when someone
finishes, the next person sits down at once. Same laptop, same model, same eight seats: 1.8 times the tokens per second.

![Static against continuous batching](media/cp3-seats.gif)

## The kindest answer is sometimes "try again"

When 192 people arrive faster than the server can work, letting them all wait means most of them wait too long. With a line of at most 8 people, the rest hear "try
again" within 3 milliseconds. The server does almost the same work (257 against 264 tokens/s), but for people who are still there.

![A flood, with and without a limit](media/cp4-flood.gif)

## A good idea with the wrong number is a bad idea

Reading long prompts in small pieces should be kinder to everyone else. With pieces of 128 tokens, newcomers waited 5.3 seconds for their first words instead of 0.24,
because a line formed behind each long prompt. Pieces of 512 kept most of the benefit. I only noticed because every
change was also tested on requests it was *not* meant to help.

## The race: where the other half is

With the same memory for conversations, and 192 people at once, vLLM is 2.1 times faster. That splits into two equal halves:

![Where the gap comes from](media/cp6-why.png)

- **It helps more people at once (28 against 19).** My server gives everyone as much memory as the longest conversation needs. vLLM hands it out in small blocks.
- **Each token takes less time (45 ms against 64).** I measured this but did not split it further.

The surprise came from switching off vLLM's compiled code. For one person it fell from 121 to 27 tokens per second, *slower* than my 38. With 192
people it only fell from 628 to 548. Compiling matters most when each step has little work in it.

## What broke

- 100 visitors made the container run out of memory: one line copied a 0.6 GB table for every token on the CPU. The dashboard had been up for a minute.
- A frozen model is worse than a dead one. The web server still answers "I'm fine". Only the question "is there work, and is it moving?" found it.
- My predictions for vLLM when busy were about three to five times too high. I wrote them down first, so I can't pretend otherwise.

## What these numbers are not

One small model, short answers, one laptop and one old GPU. Most tests ran two or three times, and each failure only once. vLLM also supports hundreds of models and does far more
than this server. The point was never to beat it, but to know what each idea buys.

Every experiment, with its prediction, its result and the mistakes, is in [`JOURNAL.md`](../JOURNAL.md).
