"""Five-pose comparison; native speed and explicitly labeled slow inspection."""
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont

R = Path(__file__).resolve().parents[1]
P = R / 'experiments/out/dog_turn_hop_motion_seed'

def font(n, bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial' + (' Bold' if bold else '') + '.ttf', n)

def place(im, path, box):
    p = Image.open(path).convert('RGBA')
    p.thumbnail(box[2:], Image.Resampling.LANCZOS)
    im.paste(p, (box[0] + (box[2]-p.width)//2, box[1] + (box[3]-p.height)//2), p)

for view in ['x', 'minus_x', 'quarter']:
    native = P / f'comparison-{view}-frames'
    slow = P / f'comparison-{view}-slow-frames'
    native.mkdir(exist_ok=False)
    slow.mkdir(exist_ok=False)
    sheet = Image.new('RGB', (2160, 1150), '#e7edf4')
    sd = ImageDraw.Draw(sheet)
    for j, i in enumerate(range(15, 20)):
        im = Image.new('RGB', (1500, 760), '#e7edf4')
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 1500, 95), fill='#14283b')
        d.text((24, 15), 'Can a motion prediction recover the missing leg poses?', font=font(31, True), fill='white')
        d.text((24, 61), 'Same saved animation and surface fit. Four new decoder steps, starting from frame 15.', font=font(23), fill='#c0d3e6')
        paths = [P/f'source_frames/{i:04d}.png', P/f'sequential/render-{view}/{i:04d}.png', P/f'render-candidate-{view}/{i:04d}.png']
        labels = [('AI VIDEO', 'Same-time source frame'), ('PREVIOUS TRACKER', 'Rigid starting pose + surface fit'), ('MOTION-AWARE TRACKER', 'Predicted next pose + same fit')]
        for k, ((title, sub), path) in enumerate(zip(labels, paths)):
            x = k * 500 + 10
            d.rounded_rectangle((x, 110, x+480, 645), radius=12, fill='#f8fafc')
            d.text((x+12, 129), title, font=font(24, True), fill='#142d46')
            d.text((x+12, 167), sub, font=font(22), fill='#476078')
            place(im, path, (x+5, 205, 470, 410))
        d.text((24, 664), f'Frame {i} / source time {i/6:.2f}s | 5 poses only | native recovery rate: 6 fps', font=font(23), fill='#142d46')
        d.text((24, 708), 'Dense mesh test. No original-mesh transfer, skeleton, skin or game export.', font=font(23), fill='#6b4e2d')
        im.save(native / f'{j:04d}.png')
        d.rectangle((0, 650, 1500, 700), fill='#e7edf4')
        d.text((24, 664), f'3x SLOW | frame {i} | frames 15-19 only | repeats for inspection; not an animation loop', font=font(23), fill='#142d46')
        im.save(slow / f'{j:04d}.png')
        sd.text((10, j*230+5), f'f{i} | source / original raw / previous tracker / neural seed / refined candidate / independent target ({view})', font=font(20), fill='#142d46')
        evidence = [paths[0], P/f'spatial/render-raw-{view}/{i:04d}.png', paths[1], P/f'render-motion_seed-{view}/{i:04d}.png', paths[2], P/f'spatial/render-independent-{view}/{i:04d}.png']
        for k, path in enumerate(evidence):
            place(sheet, path, (k*360+5, j*230+32, 350, 190))
    sheet.save(P/f'review-{view}.jpg', quality=95)
    sheet.thumbnail((1800, 1200))
    sheet.save(P/f'compact-{view}.jpg', quality=95)
    for suffix, folder, fps in [('', native, 6), ('-slow', slow, 2)]:
        mp4 = P/f'comparison-{view}{suffix}.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', str(folder/'%04d.png'), '-frames:v', '5', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', str(mp4)], check=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(mp4), '-f', 'null', '-'], check=True)
        if suffix:
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(mp4), '-filter_complex', 'scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse', '-loop', '0', str(P/f'comparison-{view}{suffix}.gif')], check=True)
print('Packaged five poses at native speed and labeled 3x slow speed.')
