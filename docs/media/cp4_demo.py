"""
The flood clip: 192 people in a few seconds, with and without a limit on the line. Drawn from the load test's own results
(experiments/cp4-flood), at 4 times real speed: uv run docs/media/cp4_demo.py     # needs ffmpeg
"""
import json
import subprocess
from PIL import Image, ImageDraw, ImageFont

FPS, SPEED, W, H, PATIENCE = 25, 4, 1280, 720, 2.0
BG, PANEL, INK, DIM, GREY = '#0d1117', '#161b22', '#e6edf3', '#8b949e', '#6e7681'
YELLOW, GREEN, RED = '#ffe600', '#00e676', '#ff1744'
MENLO = '/System/Library/Fonts/Menlo.ttc'
big, body, small = (ImageFont.truetype(MENLO, s) for s in (24, 17, 15))
COLS, TILE, GAP = 16, 31, 6


def load(name):
    return json.load(open(f'experiments/cp4-flood/{name}-rate8-rep1/results.json'))['requests']


def draw_tile(d, x, y, r, t):
    box = (x, y, x + TILE, y + TILE)
    age = t - r['sent_s']
    if age < 0:
        d.rounded_rectangle(box, 5, fill=PANEL)
    elif 'refused_after_s' in r:
        d.rounded_rectangle(box, 5, fill=BG, outline=GREY, width=1)
        d.line((x + 10, y + 10, x + TILE - 10, y + TILE - 10), fill=GREY, width=2)
        d.line((x + TILE - 10, y + 10, x + 10, y + TILE - 10), fill=GREY, width=2)
    elif age < r['first_token_s']:
        d.rounded_rectangle(box, 5, fill=RED if age > PATIENCE else GREY)
    elif age < r['latency_s']:
        d.rounded_rectangle(box, 5, fill=YELLOW)
    else:
        if r['first_token_s'] <= PATIENCE:
            d.rounded_rectangle(box, 5, fill=GREEN)
        else:
            d.rounded_rectangle(box, 5, fill=BG, outline=RED, width=4)


def frame(t, sides):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    for x0, title, people in sides:
        end = max(r['sent_s'] + r.get('latency_s', 0) for r in people)
        d.text((x0, 20), title, font=big, fill=INK)
        clock = f'{min(t, end):.0f} s'
        d.text((x0 + 586 - big.getlength(clock), 20), clock, font=big, fill=YELLOW if t >= end else DIM)
        for i, r in enumerate(people):
            draw_tile(d, x0 + i % COLS * (TILE + GAP), 64 + i // COLS * (TILE + GAP), r, t)
        line = [t - r['sent_s'] for r in people if 0 <= t - r['sent_s'] < r.get('first_token_s', 0)]
        started = [r['first_token_s'] for r in people if 'first_token_s' in r and t >= r['sent_s'] + r['first_token_s']]
        refused = sum('refused_after_s' in r and t >= r['sent_s'] for r in people)
        d.text((x0, 520), f'waiting now: {len(line):3}    longest wait so far: {max(line + started, default=0):4.1f} s', font=body,
               fill=INK)
        d.text((x0, 546), f'in time: {sum(f <= PATIENCE for f in started):3}    late: '
                          f'{sum(f > PATIENCE for f in started):3}    try again: {refused:3}', font=body, fill=INK)
    x = 30
    for color, label in ((GREY, 'waiting'), (RED, 'waiting over 2 s'), (YELLOW, 'answer being written'),
                         (GREEN, 'done, started in time'), (BG, 'done, started too late')):
        d.rounded_rectangle((x, 610, x + 18, 628), 4, fill=color, outline=RED if color == BG else None, width=3)
        d.text((x + 26, 610), label, font=small, fill=DIM)
        x += 50 + small.getlength(label)
    d.text((x, 610), 'x  told to try again', font=small, fill=DIM)
    d.text((30, H - 50), f'Each square is one person: 192 requests, 8 per second. Real llm-serve runs on a MacBook Air, {SPEED}x speed',
           font=small, fill=DIM)
    return img


if __name__ == '__main__':
    sides = [(30, 'No limit on the line', load('budget-noline')), (664, 'Line of 8, then "try again"', load('budget-line8'))]
    end, out = max(r['sent_s'] + r.get('latency_s', 0) for s in sides for r in s[2]), 'docs/media/cp4-flood'
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r',
                               str(FPS), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '18', f'{out}.mp4'], stdin=subprocess.PIPE)
    for i in range(int((end / SPEED + 2.5) * FPS)):  # hold the last picture for 2.5 s
        ffmpeg.stdin.write(frame(i / FPS * SPEED, sides).tobytes())
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f'{out}.mp4', '-vf',
                    'fps=12.5,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none', f'{out}.gif'], check=True)
