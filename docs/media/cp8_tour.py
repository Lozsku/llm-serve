"""
The whole project in one clip: a card with the question and the result, then the clip that shows it.

    uv run docs/media/cp8_tour.py     # needs ffmpeg and the other clips in this folder
"""
import subprocess
from PIL import Image, ImageDraw, ImageFont

FPS, W, H, HOLD = 25, 1280, 720, 2.6  # seconds per card
BG, INK, DIM, YELLOW, RED, GREEN = '#0d1117', '#e6edf3', '#8b949e', '#ffe600', '#ff1744', '#00e676'
MENLO = '/System/Library/Fonts/Menlo.ttc'
huge, big, body = (ImageFont.truetype(MENLO, s) for s in (52, 30, 22))
OUT = 'docs/media/cp8-tour.mp4'
TOUR = [  # lines of the card with their colour, then the clip that follows
    ([('llm-serve', huge, YELLOW), ('An LLM server built from scratch,', big, INK), ('one idea at a time, each one measured', big, INK)], 'cp1-streaming'),
    ([('Never an empty seat', huge, YELLOW), ('Continuous batching', big, INK), ('106 to 191 tokens per second', big, GREEN)], 'cp3-seats'),
    ([('Too many people', huge, YELLOW), ('A limit on the line', big, INK), ('In time for 84 of 192 people instead of 36', big, GREEN)], 'cp4-flood'),
    ([('Read once, remembered', huge, YELLOW), ('Prefix cache', big, INK), ('The last of 8 waits 0.26 s instead of 4.05 s', big, GREEN)], 'cp5-remember'),
    ([('Break it on purpose', huge, YELLOW), ('Kubernetes, live dashboard', big, INK), ('It recovers by itself in at most 32 s', big, GREEN)], 'cp7-failures'),
    ([('Against vLLM', huge, YELLOW), ('Same GPU, same memory', big, INK), ('48% of its speed, and we know why', big, GREEN)], 'cp6-race'),
    ([('Where the other half is', huge, YELLOW), ('vLLM fits 1.44x more people in the same memory', big, INK), ('and is 1.44x quicker for each of them', big, INK),
      ('Every number: JOURNAL.md', body, DIM)], None)]


def card(lines):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    y = (H - sum(font.size + 26 for _, font, _ in lines)) // 2
    for text, font, color in lines:
        d.text(((W - font.getlength(text)) / 2, y), text, font=font, fill=color)
        y += font.size + 26
    return img


if __name__ == '__main__':
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                               '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)
    for lines, clip in TOUR:
        ffmpeg.stdin.write(card(lines).tobytes() * int(HOLD * FPS))
        if clip:  # every clip at its own speed, one of them is a little taller
            ffmpeg.stdin.write(subprocess.check_output([
                'ffmpeg', '-loglevel', 'error', '-i', f'docs/media/{clip}.mp4', '-vf',
                f'scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color={BG.replace("#", "0x")}',
                '-r', str(FPS), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']))
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
