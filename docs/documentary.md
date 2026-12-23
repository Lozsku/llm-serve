# Documentary notes

The story told from [`JOURNAL.md`](../JOURNAL.md), one chapter per checkpoint. Visuals are in [`media/`](media).

## Chapter 0: The line

**The hook.** One laptop, one AI model. What happens when 24 people ask it something at once?

**What happened.** The first server helps one person at a time, like a shop with one till. At one request every two seconds
it feels fine: about a second each. At two per second the typical wait becomes 6.5 seconds.

**The surprise.** The model never got slower. It spent about 0.8 seconds on each request every time. At the busiest
load, 86% of the time was spent standing in line.

**Behind the scenes.** The installer quietly chose a years-old library that had never heard of our model.

**Numbers for the screen.** 81 tokens per second, the ceiling · 0.8 s of work · 6.5 s typical wait · 72 of 72 tokens match the
official model.

**Visuals.** `cp0-timeline.png` (the grey bars growing) · `cp0-latency.png` · `cp0-api-page.png`

## Chapter 1: Words as they come

**The hook.** The same answer, the same total time. Why does one feel instant and the other feel broken?

**What happened.** The server learned to send each word as it is written, in the same format OpenAI uses. On a quiet server
the first words arrive in 0.08 seconds instead of a full answer after 1.1.

**The surprise.** On a busy server, streaming does almost nothing. You still stand in line for 6 seconds, then watch the words appear.

**Behind the scenes.** The first test claimed the longer route was faster. It was the test that was wrong: one contestant always
got to run on a warm track. Also, the first demo clip had the model blaming the blue sky on ozone, so the question was changed.

**Numbers for the screen.** 0.08 s to the first words · 0 measurable cost for the API · 6.0 s in line when busy.

**Visuals.** `cp1-streaming.mp4` · `cp1-words.png` · `cp1-first-words.png`
