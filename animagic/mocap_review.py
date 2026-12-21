"""Fixed-framing diagnostic skeleton comparison; never an automatic visual pass."""
from pathlib import Path
import subprocess

import numpy as np


def skeleton_preview(settings, rig, motion_path, rig_input, crops, out):
    from PIL import Image, ImageDraw
    motion, z = np.load(motion_path), np.load(rig_input)
    T, fps = len(motion['position']), float(motion['fps'])
    source = sorted(Path(crops).glob('*.png'))
    if len(source) != T:
        raise ValueError('Skeleton review source frame count mismatch')
    def camera(points):
        return (points-rig.heads[0])@z['A'].T
    clouds = [camera(motion[k]) for k in ('learned_position', 'inferred_position', 'position')]
    other = clouds[-1]@np.array([[0., 0, 1], [0, 1, 0], [-1, 0, 0]])
    clouds.append(other)
    all_xy = np.concatenate([c[..., :2].reshape(-1, 2) for c in clouds])
    center = (all_xy.min(0)+all_xy.max(0))/2
    extent = max(np.ptp(all_xy, axis=0).max(), 1e-6)*1.15
    width, height = 260, 320
    titles = ['AI source crop', 'Learned rotations', 'Inferred joints', 'Selected decoder', 'Decoder: other view']
    folder = Path(out)/'review_frames'
    folder.mkdir()
    samples = set(np.linspace(0, T-1, 8).round().astype(int).tolist())
    sheet = Image.new('RGB', (width*5, height*len(samples)), 'white')
    row_index = 0
    for t in range(T):
        row = Image.new('RGB', (width*5, height), 'white')
        draw = ImageDraw.Draw(row)
        for k, title in enumerate(titles):
            draw.text((k*width+8, 8), title, fill='black')
            draw.text((k*width+8, 25), f'{t/fps:.2f}s | diagnostic', fill='black')
        image = Image.open(source[t]).convert('RGB')
        image.thumbnail((width, width))
        row.paste(image, ((width-image.width)//2, 55+(width-image.height)//2))
        for k, cloud in enumerate(clouds, 1):
            xy = (cloud[t, :, :2]-center)/extent
            xy = xy*np.array([width*.9, -width*.9])+[k*width+width/2, 55+width/2]
            for j, parent in enumerate(rig.parents):
                if parent >= 0:
                    draw.line([tuple(xy[parent]), tuple(xy[j])], fill=(45, 90, 165), width=3)
                x, y = xy[j]
                draw.ellipse((x-3, y-3, x+3, y+3), fill=(185, 65, 65))
        row.save(folder/f'{t:04d}.png')
        if t in samples:
            sheet.paste(row, (0, height*row_index))
            row_index += 1
    sheet.save(Path(out)/'skeleton_phases.jpg')
    for name, rate in [('skeleton.mp4', fps), ('skeleton_slow.mp4', fps/2)]:
        subprocess.run([settings.ffmpeg_bin, '-y', '-v', 'error', '-framerate', str(rate),
                        '-i', str(folder/'%04d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-crf', '18', str(Path(out)/name)], check=True)
    return dict(skeleton_preview=str(Path(out)/'skeleton.mp4'),
                skeleton_slow=str(Path(out)/'skeleton_slow.mp4'), skeleton_phases=str(Path(out)/'skeleton_phases.jpg'))
