"""
The streaming demo clip. Asks the real server the same question twice, one after the other, and notes when each piece of
text arrives. Then draws both answers side by side at real speed. Start server.py first, then:

    uv run docs/media/cp1_demo.py        # writes cp1-streaming.gif and cp1-streaming.mp4 (needs ffmpeg)
"""
import json
import subprocess
import time
import httpx
from PIL import Image, ImageDraw, ImageFont

URL = 'http://127.0.0.1:8000/v1/chat/completions'
QUESTION = 'Write a two-paragraph story about a small robot who finds a lighthouse.'
FPS, W, H = 25, 1280, 720
BG, PANEL, INK, DIM, AMBER = '#0d1117', '#161b22', '#e6edf3', '#8b949e', '#fbbf24'
MENLO = '/System/Library/Fonts/Menlo.ttc'
big, body, small = (ImageFont.truetype(MENLO, s) for s in (26, 16, 17))


def ask(stream):
    """[(seconds since asking, text so far), ...] exactly as it reached us."""
    request = {'messages': [{'role': 'user', 'content': QUESTION}], 'max_tokens': 230, 'stream': stream}
    start, text, seen = time.perf_counter(), '', []
    if not stream:
        answer = httpx.post(URL, json=request, timeout=60).json()
        return [(time.perf_counter() - start, answer['choices'][0]['message']['content'])]
    with httpx.stream('POST', URL, json=request, timeout=60) as r:
        for line in r.iter_lines():
            if line.startswith('data: {'):
                text += json.loads(line[6:])['choices'][0]['delta'].get('content', '')
                seen.append((time.perf_counter() - start, text))
    return seen


def wrap(text, width):
    lines = []
    for paragraph in text.split('\n'):
        line = ''
        for word in paragraph.split(' '):
            if line and body.getlength(f'{line} {word}') > width:
                lines, line = lines + [line], word
            else:
                line = f'{line} {word}' if line else word
        lines.append(line)
    return lines


def frame(t):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 24), f'> {QUESTION}', font=small, fill=INK)
    for x, title, events in ((40, 'All at once', whole), (650, 'Streamed', stream)):
        arrived = [e for e in events if e[0] <= t]
        done = len(arrived) == len(events)
        d.rounded_rectangle((x, 70, x + 590, H - 50), 14, fill=PANEL)
        d.text((x + 24, 90), title, font=big, fill=AMBER)
        clock = f'{min(t, events[-1][0]):.1f} s'
        d.text((x + 566 - big.getlength(clock), 90), clock, font=big, fill=INK if done else DIM)
        lines = wrap(arrived[-1][1], 540) if arrived else ['waiting' + '.' * (int(t * 3) % 4)]
        for i, line in enumerate(lines):
            d.text((x + 24, 140 + i * 22), line, font=body, fill=INK if arrived else DIM)
    d.text((40, H - 34), 'Two real requests to llm-serve on a MacBook Air (Qwen3-0.6B), replayed side by side at real speed',
           font=small, fill=DIM)
    assert 140 + len(lines) * 22 < H - 50, 'the answer does not fit in its panel'
    return img


ask(True)  # warm up
whole, stream = ask(False), ask(True)
assert whole[-1][1] == stream[-1][1], 'both ways should give the same answer'
end = max(whole[-1][0], stream[-1][0])
print(f'all at once: {whole[-1][0]:.2f} s   streamed: first words {stream[0][0]:.2f} s, done {stream[-1][0]:.2f} s')

out = 'docs/media/cp1-streaming'
ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '18', f'{out}.mp4'], stdin=subprocess.PIPE)
for i in range(int((end + 2.5) * FPS)):  # hold the finished answers for 2.5 s
    ffmpeg.stdin.write(frame(i / FPS).tobytes())
ffmpeg.stdin.close()
assert ffmpeg.wait() == 0
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f'{out}.mp4', '-vf',
                'fps=12.5,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48[p];[b][p]paletteuse=dither=none',
                f'{out}.gif'], check=True)
