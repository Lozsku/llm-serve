"""
The continuous batching clip: 14 people ask at once, and there are 8 seats. Start the server in one mode, then record it:

    uv run server.py 8 static          uv run docs/media/cp3_demo.py record static
    uv run server.py 8                 uv run docs/media/cp3_demo.py record continuous
    uv run docs/media/cp3_demo.py draw # writes cp3-seats.gif and cp3-seats.mp4 (needs ffmpeg)
"""
import asyncio
import json
import subprocess
import sys
import time
import httpx
from PIL import Image, ImageDraw, ImageFont

URL = 'http://127.0.0.1:8000/v1/chat/completions'
FOLDER = 'experiments/cp3-demo'
TOPICS = ['a lighthouse', 'a lost key', 'the moon', 'an old train', 'a small robot', 'a paper boat', 'a snowy owl',
          'a clockmaker', 'a desert cat', 'a glass bridge', 'a brave snail', 'a rainy market', 'a whale', 'a kite']
LENGTHS = [200, 40, 60, 160, 40, 90, 50, 70, 120, 60, 110, 50, 90, 70]
SEATS, FPS, W, H = 8, 25, 1280, 760
BG, PANEL, INK, DIM, EMPTY = '#0d1117', '#161b22', '#e6edf3', '#8b949e', '#484f58'
YELLOW = '#ffe600'
MENLO = '/System/Library/Fonts/Menlo.ttc'
big, body, small = (ImageFont.truetype(MENLO, s) for s in (24, 11, 15))


async def ask(client, i, start):
    """When each piece of person i's answer arrived."""
    request = {'messages': [{'role': 'user', 'content': f'Write a story about {TOPICS[i]}.'}], 'max_tokens': LENGTHS[i],
               'stream': True, 'ignore_eos': True}
    text, seen = '', []
    async with client.stream('POST', URL, json=request) as r:
        async for line in r.aiter_lines():
            if line.startswith('data: {'):
                text += json.loads(line[6:])['choices'][0]['delta'].get('content', '')
                seen.append([time.perf_counter() - start, text])
    return seen


async def record(mode):
    async with httpx.AsyncClient(timeout=60) as client:
        for _ in range(2):  # the first round is a warm-up
            start, tasks = time.perf_counter(), []
            for i in range(len(TOPICS)):
                tasks.append(asyncio.create_task(ask(client, i, start)))
                await asyncio.sleep(0.005)  # keep the order of arrival
            people = await asyncio.gather(*tasks)
    json.dump(people, open(f'{FOLDER}/{mode}.json', 'w'))
    print(mode, f'everyone done after {max(p[-1][0] for p in people):.2f} s')


def seat_plan(people):
    """Which seat to draw each person in: the first one that is free when their answer starts."""
    free_at, plan = [0.0] * SEATS, []
    for p in people:
        seat = min(range(SEATS), key=lambda s: (free_at[s] > p[0][0], s))
        assert free_at[seat] <= p[0][0], 'more than 8 people were seated at once'
        free_at[seat] = p[-1][0]
        plan.append(seat)
    return plan


def wrap(text, width, rows):
    lines, line = [], ''
    for word in text.split():
        if line and body.getlength(f'{line} {word}') > width:
            lines, line = lines + [line], word
        else:
            line = f'{line} {word}' if line else word
    return (lines + [line])[-rows:]


def frame(t, sides):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    for x0, title, people, plan in sides:
        end = max(p[-1][0] for p in people)
        d.text((x0, 20), title, font=big, fill=INK)
        clock = f'{min(t, end):.1f} s'
        d.text((x0 + 600 - big.getlength(clock), 20), clock, font=big, fill=YELLOW if t >= end else DIM)
        waiting = sum(p[0][0] > t for p in people)
        d.text((x0, 54), f'waiting in line: {waiting}' if waiting else 'nobody waiting', font=small, fill=DIM)
        for seat in range(SEATS):
            x, y = x0 + (seat % 2) * 303, 84 + (seat // 2) * 158
            here = [i for i, s in enumerate(plan) if s == seat and people[i][0][0] <= t]
            i = here[-1] if here else None
            writing = i is not None and t < people[i][-1][0]
            color = YELLOW if writing else EMPTY
            d.rounded_rectangle((x, y, x + 297, y + 150), 10, fill=PANEL, outline=color, width=2)
            if i is None:
                continue
            d.text((x + 12, y + 8), f'{i + 1}. {TOPICS[i]}' + ('' if writing else '  (done, seat empty)'), font=body, fill=color)
            text = [e[1] for e in people[i] if e[0] <= t][-1]
            for row, line in enumerate(wrap(text, 273, 8)):
                d.text((x + 12, y + 27 + row * 14.5), line, font=body, fill=INK if writing else EMPTY)
    d.text((30, H - 30), '14 people ask at once, 8 seats. Real llm-serve runs on a MacBook Air (Qwen3-0.6B), replayed at real speed',
           font=small, fill=DIM)
    return img


def draw():
    sides = []
    for x0, mode, title in ((30, 'static', 'Static batching'), (650, 'continuous', 'Continuous batching')):
        people = json.load(open(f'{FOLDER}/{mode}.json'))
        sides.append((x0, title, people, seat_plan(people)))
    end, out = max(p[-1][0] for s in sides for p in s[2]), 'docs/media/cp3-seats'
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r',
                               str(FPS), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '18', f'{out}.mp4'], stdin=subprocess.PIPE)
    for i in range(int((end + 2) * FPS)):  # hold the finished table for 2 s
        ffmpeg.stdin.write(frame(i / FPS, sides).tobytes())
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f'{out}.mp4', '-vf',
                    'fps=12.5,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none', f'{out}.gif'], check=True)


if __name__ == '__main__':
    draw() if sys.argv[1] == 'draw' else asyncio.run(record(sys.argv[2]))
