"""Build a labeled comparison of SV4D's input and four generated views."""
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def main():
    out = Path('experiments/out/sv4d')
    labels = Image.new('RGBA', (1152, 768), (0, 0, 0, 0))
    draw = ImageDraw.Draw(labels)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 20)
    for i, title in enumerate(['Input video', 'Generated: +60 degrees', 'Generated: +120 degrees',
                               'Generated: +180 degrees', 'Generated: +240 degrees']):
        x, y = (i % 3)*384, (i // 3)*384
        draw.rectangle((x, y, x+383, y+39), fill='#19202a')
        draw.text((x+12, y+8), title, font=font, fill='white')
    draw.rectangle((768, 384, 1151, 767), fill='#19202a')
    draw.multiline_text((790, 455), 'SV4D 2.0 trial\n\nSame 21 input frames\nFour inferred camera views\n\n12 fps; repeated 4 times\nHidden motion is unverified',
                        font=font, fill='white', spacing=10)
    labels.save(out/'labels.png')
    cmd = ['ffmpeg', '-v', 'error', '-y']
    files = ['000000_process_input.mp4'] + [f'000000_v{v:03d}.mp4' for v in range(1, 5)]
    for name in files:
        cmd += ['-stream_loop', '3', '-r', '12', '-i', str(out/'outputs'/name)]
    cmd += ['-i', str(out/'labels.png')]
    filters = ';'.join(f'[{i}:v]scale=384:384[v{i}]' for i in range(5))
    filters += ';[v0][v1][v2][v3][v4]xstack=inputs=5:layout=0_0|384_0|768_0|0_384|384_384:fill=black[grid]'
    filters += ';[grid][5:v]overlay=0:0[out]'
    cmd += ['-filter_complex', filters, '-map', '[out]', '-an', '-c:v', 'libx264', '-crf', '18', str(out/'comparison.mp4')]
    subprocess.run(cmd, check=True)
    print(out/'comparison.mp4')


if __name__ == '__main__':
    main()
