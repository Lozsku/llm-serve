"""
The race: 192 people ask at once, llm-serve and vLLM with the same memory. Drawn from the Kaggle results
(experiments/cp6-vllm, first round) at 3 times real speed: uv run docs/media/cp6_demo.py     # needs ffmpeg
"""
import json
import subprocess
from PIL import Image, ImageDraw, ImageFont

FPS, SPEED, W, H = 25, 3, 1280, 720
BG, INK, DIM, YELLOW, RED, GREEN = '#0d1117', '#e6edf3', '#8b949e', '#ffe600', '#ff1744', '#00e676'
MENLO = '/System/Library/Fonts/Menlo.ttc'
big, body, small = (ImageFont.truetype(MENLO, s) for s in (26, 17, 15))
COLS, TILE, GAP = 16, 30, 6


def load(server):
    requests = json.load(open(f'experiments/cp6-vllm/{server}-rep1/mixed-flood/results.json'))['requests']
    return [(r['sent_s'] + r['first_token_s'], r['sent_s'] + r['latency_s']) for r in requests]


SIDES = [(32, 'llm-serve', load('ours')), (674, 'vLLM, same memory', load('vllm-equal'))]
END = max(done for _, _, people in SIDES for _, done in people)


def frame(t):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    for x, title, people in SIDES:
        end = max(done for _, done in people)
        clock = f'{min(t, end):.1f} s'
        d.text((x, 24), title, font=big, fill=INK)
        d.text((x + 570 - big.getlength(clock), 24), clock, font=big, fill=GREEN if t >= end else DIM)
        for i, (first, done) in enumerate(people):
            a, b = x + i % COLS * (TILE + GAP), 80 + i // COLS * (TILE + GAP)
            d.rounded_rectangle((a, b, a + TILE, b + TILE), 5, fill=RED if t < first else YELLOW if t < done else GREEN)
        waiting, finished = sum(t < f for f, _ in people), sum(t >= done for _, done in people)
        left = x
        for color, label in ((RED, f'waiting {waiting}'), (YELLOW, f'answering {len(people) - waiting - finished}'), (GREEN, f'done {finished}')):
            d.rounded_rectangle((left, 536, left + 18, 554), 4, fill=color)
            d.text((left + 26, 535), label, font=body, fill=INK)
            left += 195
        if t >= end:
            d.text((x, 590), f'everyone answered after {end:.1f} s', font=big, fill=GREEN)
    d.text((32, H - 40), f'192 people ask at the same moment, one square each. Same model, same Tesla T4. Real results, {SPEED}x speed',
           font=small, fill=DIM)
    return img


if __name__ == '__main__':
    out = 'docs/media/cp6-race'
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r',
                               str(FPS), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '18', f'{out}.mp4'], stdin=subprocess.PIPE)
    for i in range(int((END / SPEED + 3) * FPS)):  # hold the last picture for 3 s
        ffmpeg.stdin.write(frame(i / FPS * SPEED).tobytes())
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f'{out}.mp4', '-vf',
                    'fps=12.5,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none', f'{out}.gif'], check=True)
