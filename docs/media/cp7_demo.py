"""
The failure clip: a visitor every second while the server is broken in four ways. Drawn from the failure test's own results
(experiments/cp7-failures), at 10 times real speed: uv run docs/media/cp7_demo.py     # needs ffmpeg
"""
import json
import subprocess
from PIL import Image, ImageDraw, ImageFont

FPS, SPEED, W, H = 25, 10, 1280, 720
BG, PANEL, INK, DIM, GREY = '#0d1117', '#161b22', '#e6edf3', '#8b949e', '#6e7681'
YELLOW, RED, GREEN, ORANGE = '#ffe600', '#ff1744', '#00e676', '#ff9100'
MENLO = '/System/Library/Fonts/Menlo.ttc'
big, body, small = (ImageFont.truetype(MENLO, s) for s in (26, 17, 15))
WHAT = {'crash': 'I kill the server', 'hang': 'I freeze the model', 'flood': '20 extra people per second', 'bad release': 'I install a broken version'}
ALERTS = ['Server down', 'Model stuck', 'Too many people', 'Broken answers']
RESULTS = {'answered': GREEN, 'told to try again': ORANGE}  # anything else: red
COLS, TILE, GAP, X0, WIDE = 44, 22, 5, 180, 1070

data = json.load(open('experiments/cp7-failures/results.json'))
end = len(data['visitors'])


def frame(t):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    now = [b for b in data['broken'] if b['began'] <= t]
    d.text((30, 20), WHAT[now[-1]['name']] if now else 'All is well', font=big, fill=YELLOW if now else INK)
    clock = f'{min(t, end):.0f} s'
    d.text((W - 30 - big.getlength(clock), 20), clock, font=big, fill=DIM)

    d.text((30, 72), 'What the dashboard says', font=body, fill=DIM)
    for k, name in enumerate(ALERTS):
        y = 102 + k * 40
        d.text((30, y + 6), name, font=small, fill=INK)
        d.rectangle((X0, y, X0 + WIDE, y + 30), fill=PANEL)
        d.rectangle((X0, y, X0 + WIDE * min(t, end) / end, y + 30), fill=GREEN)
        for s in data['alerts'].get(name, []):
            if s <= min(t, end - 1):
                d.rectangle((X0 + WIDE * s / end, y, X0 + WIDE * min(s + 1, t, end) / end, y + 30), fill=RED)
    for b in now:
        x = X0 + WIDE * b['began'] / end
        d.line((x, 96, x, 262), fill=YELLOW, width=3)
        d.text((x + 4, 266), b['name'], font=small, fill=YELLOW)

    d.text((30, 312), 'What the visitors see: one person per square, one new person per second', font=body, fill=DIM)
    counts = {'answered': 0, 'told to try again': 0, 'no answer': 0}
    for i, v in enumerate(data['visitors']):
        x, y = 48 + i % COLS * (TILE + GAP), 346 + i // COLS * (TILE + GAP)
        if t < v['came']:
            color = PANEL
        elif t < v['came'] + v['took']:
            color = GREY
        else:
            color = RESULTS.get(v['result'], RED)
            counts[v['result'] if v['result'] in counts else 'no answer'] += 1
        d.rounded_rectangle((x, y, x + TILE, y + TILE), 4, fill=color)
    x = 48
    for color, label in ((GREY, 'waiting'), (GREEN, f'answered: {counts["answered"]}'), (ORANGE, f'told to try again: {counts["told to try again"]}'),
                         (RED, f'no answer: {counts["no answer"]}')):
        d.rounded_rectangle((x, 516, x + 18, 534), 4, fill=color)
        d.text((x + 28, 515), label, font=body, fill=INK)
        x += 80 + body.getlength(label)
    if t >= end:
        d.text((48, 580), 'It came back by itself every time.', font=big, fill=GREEN)
    d.text((30, H - 40), f'llm-serve in a small Kubernetes cluster on a MacBook Air. Real results, {SPEED}x speed', font=small, fill=DIM)
    return img


if __name__ == '__main__':
    out = 'docs/media/cp7-failures'
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r',
                               str(FPS), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '18', f'{out}.mp4'], stdin=subprocess.PIPE)
    for i in range(int((end / SPEED + 3) * FPS)):  # hold the last picture for 3 s
        ffmpeg.stdin.write(frame(i / FPS * SPEED).tobytes())
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f'{out}.mp4', '-vf',
                    'fps=12.5,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none', f'{out}.gif'], check=True)
