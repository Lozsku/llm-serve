"""
The remembering clip: 8 people ask about the same long document at the same moment, with and without the prefix store.

    uv run docs/media/cp5_demo.py record    # run both servers for real, save every piece of text with its time
    uv run docs/media/cp5_demo.py draw      # needs ffmpeg
"""
import asyncio
import json
import subprocess
import sys
import time
import httpx
from PIL import Image, ImageDraw, ImageFont

FPS, W, H = 25, 1280, 720
BG, PANEL, INK, DIM, YELLOW, RED, GREEN = '#0d1117', '#161b22', '#e6edf3', '#8b949e', '#ffe600', '#ff1744', '#00e676'
MENLO = '/System/Library/Fonts/Menlo.ttc'
big, body, small = (ImageFont.truetype(MENLO, s) for s in (24, 16, 15))
DATA, OUT = 'experiments/cp5-demo/recording.json', 'docs/media/cp5-remember'
URL = 'http://127.0.0.1:8000/v1'
ROOMS = ['ships', 'maps', 'clocks', 'coins', 'masks', 'bells', 'kites', 'lamps']
GUIDE = 'You are the guide of a museum. Here is the handbook.\n' + '\n'.join(
    f'Room {i}: shows {ROOMS[i % 8]} from the year {1500 + 3 * i}. It opens at {8 + i % 4} and closes at {16 + i % 5}.' for i in range(1, 61))


async def ask(client, i, start, log):
    question = f'Write two sentences welcoming visitors who love {ROOMS[i]}.'
    body = {'messages': [{'role': 'system', 'content': GUIDE}, {'role': 'user', 'content': question}], 'max_tokens': 40, 'stream': True}
    async with client.stream('POST', f'{URL}/chat/completions', json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith('data: {'):
                text = json.loads(line[6:])['choices'][0]['delta'].get('content')
                if text:
                    log.append([time.perf_counter() - start, i, text])


async def visit(prefix):
    server = subprocess.Popen(['.venv/bin/python', 'server.py', '--prefix', str(prefix)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            while True:
                try:
                    await client.get(f'{URL}/models')
                    break
                except httpx.ConnectError:
                    assert server.poll() is None, 'the server did not start'
                    await asyncio.sleep(0.5)
            await ask(client, 0, 0, [])  # one earlier visitor: warms up the GPU, and gives the store something to remember
            log, start = [], time.perf_counter()
            await asyncio.gather(*(ask(client, i, start, log) for i in range(8)))
            return log
    finally:
        server.terminate()
        server.wait()


def frame(t, sides):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    for x, title, log in sides:
        first = [min(when for when, j, _ in log if j == i) for i in range(8)]
        end, started = max(e[0] for e in log), sum(f <= t for f in first)
        d.text((x, 20), title, font=big, fill=INK)
        clock = f'{min(t, end):.1f} s'
        d.text((x + 586 - big.getlength(clock), 20), clock, font=big, fill=YELLOW if t >= end else DIM)
        for i in range(8):
            y = 64 + i * 66
            last = max(when for when, j, _ in log if j == i)
            color = RED if t < first[i] else YELLOW if t < last else GREEN
            d.rounded_rectangle((x, y, x + 586, y + 58), 6, fill=PANEL, outline=color, width=2)
            if t < first[i]:
                d.text((x + 14, y + 19), 'waiting for the first word', font=body, fill=RED)
                continue
            text = ''.join(piece for when, j, piece in log if j == i and when <= t).replace('\n', ' ')
            words, lines = text.split(' '), ['']
            for w in words:
                if body.getlength(lines[-1] + ' ' + w) > 556:
                    lines.append('')
                lines[-1] = (lines[-1] + ' ' + w).strip()
            for k, line in enumerate(lines[-2:]):  # like a chat window: the newest two lines
                d.text((x + 14, y + 9 + k * 21), line, font=body, fill=INK if t >= last else YELLOW)
        d.text((x, 606), f'people who have their first word: {started} of 8', font=body, fill=INK)
        if started == 8:
            d.text((x, 632), f'the last one waited {max(first):.2f} s', font=body, fill=YELLOW)
    d.text((30, H - 40), '8 people ask about the same long handbook at once. A real llm-serve run on a MacBook Air, at real speed',
           font=small, fill=DIM)
    return img


def draw():
    data = json.load(open(DATA))
    sides = [(30, 'Read again for everyone', data['forget']), (664, 'Read once, remembered', data['remember'])]
    end = max(e[0] for s in sides for e in s[2])
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r',
                               str(FPS), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '18', f'{OUT}.mp4'], stdin=subprocess.PIPE)
    for i in range(int((end + 2.5) * FPS)):  # hold the last picture for 2.5 s
        ffmpeg.stdin.write(frame(i / FPS, sides).tobytes())
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f'{OUT}.mp4', '-vf',
                    'fps=12.5,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none', f'{OUT}.gif'], check=True)


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        import os
        os.makedirs('experiments/cp5-demo', exist_ok=True)
        json.dump({'forget': asyncio.run(visit(0)), 'remember': asyncio.run(visit(4096))}, open(DATA, 'w'))
    else:
        draw()
