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
