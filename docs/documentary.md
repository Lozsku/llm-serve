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

## Chapter 2: The bus that waits

**The hook.** Eight people can ride at once. So why is the bus half empty?

**What happened.** The server learned to answer eight people together, like a bus instead of a taxi. The typical wait at 2 requests per
second fell from 12 seconds to 6.

**The surprise.** Almost half the seats are empty. Someone who wants 16 words gets off early, but nobody may take the seat until the
person who wants 128 has arrived. With every seat full, the same laptop writes 407 tokens (pieces of words) a second; in real traffic, 109.

**Behind the scenes.** The prediction was 140 and the result was 109. The missing speed was hiding in the filler: short prompts are
padded to match the longest one, and everyone pays for its length.

**Numbers for the screen.** 12 s to 6 s typical wait · 48% empty seats · 407 possible, 109 achieved.

**Visuals.** `cp2-timeline.png` (the steps of the bus leaving) · `cp2-empty-seats.png` · `cp2-batch-size.png`

## Chapter 3: Never an empty seat

**The hook.** Same laptop, same model, same eight seats. One rule changes, and it is almost twice as fast.

**What happened.** The bus became a restaurant. When someone finishes, the next person sits down at once, while everyone else keeps
eating. At 4 requests per second the typical answer went from 12.6 seconds to 4.5. At 2 per second the line disappeared.

**The surprise.** While people are waiting, 98% of the seats are in use, against 44% before.

**Behind the scenes.** Three answers changed by a word when the table was shared. It looked like a bug. In full precision all 16
matched: the model had been torn between two words, and rounding tipped it.

**Numbers for the screen.** 106 to 191 tokens per second · 12.6 s to 4.5 s · 44% to 98% of seats in use.

**Visuals.** `cp3-seats.mp4` (the best clip so far) · `cp3-compare.png` · `cp3-timeline.png`

## Chapter 4: The kindness of saying no

**The hook.** 192 people show up at a laptop that can serve half of them. What is the kindest thing it can do?

**What happened.** Letting everyone wait sounds fair. It meant that 8 in 10 waited too long, and the last ones 19 seconds. With a line of at
most 8 people, the rest hear "try again" within 3 milliseconds, and more than twice as many people are served in time.

**The surprise.** Saying no does not make the server slower. It does the same work, for people who are still there.

**Behind the scenes.** The attack tests: 200 people at once, giant conversations, 20 people walking out together. Nothing broke. The only
thing that failed was a test client that refused to try again.

**Numbers for the screen.** 15 to 36 to 84 people in time, out of 192 · longest wait 32 s to 2.7 s · 21 conversations in the space of 8.

**Visuals.** `cp4-flood.mp4` (the wall of red) · `cp4-waiting.png` · `cp4-outcomes.png`

## Chapter 5: The server that remembers

**The hook.** Every chatbot starts every conversation by reading the same long instructions. Every single time, for every single person.

**What happened.** The server now keeps what it has read. 8 people ask about the same handbook: the last one used to wait 4 seconds, now a
quarter of a second. The answers are word for word the same.

**The surprise.** The second idea backfired. Reading long prompts in small pieces should be kinder to everyone. It made newcomers wait 20
times longer, because the pieces were too small. Four times bigger pieces fixed it.

**Behind the scenes.** The first clip looked even better, 7.6 seconds against 0.3. It was thrown away: both sides used the bad setting, so the
comparison was unfair.

**Numbers for the screen.** 4.05 s to 0.26 s · 96% of the reading skipped · 0.24 s to 5.3 s with pieces that are too small.

**Visuals.** `cp5-remember.mp4` (red rows turning yellow one by one, against all at once) · `cp5-prefix.png`

## Chapter 7: Break it on purpose

(Filmed before chapter 6, the race against vLLM.)

**The hook.** What happens when you kill your own server while people are using it?

**What happened.** Four attacks in four minutes. Kill it: back in 7 seconds. Freeze it: 32 seconds. Flood it: nobody is left without a reply. Install a
broken version: nobody even notices.

**The surprise.** The worst failure is the quiet one. A frozen model behind a friendly web server looks healthy from the outside.

**Behind the scenes.** The first crash was not on the script. 100 visitors made the server run out of memory, because it copied a 0.6 GB table for every word.
The dashboard had been running for one minute and had already found a real bug.

**Numbers for the screen.** 7 s, 32 s, 20 s, 0 s · 4.0 GB to 3.4 GB · the dashboard names the trouble after 2 to 6 seconds.

**Visuals.** `cp7-failures.mp4` · `cp7-dashboard.png` (the real Grafana)

## Chapter 6: The race

**The hook.** A few hundred lines of Python against vLLM, a server used all over the world. Same GPU, same model, 192 people at once.

**What happened.** vLLM answers everyone in 18.5 seconds. The small server needs 38.5. It loses, at about half the speed, and we can say exactly where.

**The surprise.** Take away vLLM's compiled code and give it one person: now it is the slower one, 27 tokens per second against 38.

**Behind the scenes.** The free GPU was guarded by a phone check, a queue of 18 minutes, and a notebook that once stopped halfway without a word.
The predictions for vLLM when busy were three to five times too high.

**Numbers for the screen.** 302 against 628 tokens per second · 19 against 28 people at once · 64 against 45 ms per token · 13 s against 148 s to start.

**Visuals.** `cp6-race.mp4` (two walls turning green) · `cp6-why.png` (the gap in two halves) · `cp6-speed.png`

## Chapter 8: What it was worth

**The hook.** A handful of ideas, one laptop, one free GPU. Which ones mattered?

**The answer.** Mostly one rule: never leave a seat empty. After that, remembering what was already read, and being honest when it is full.

**Visuals.** `cp8-tour.mp4` (the whole project in 95 seconds)
