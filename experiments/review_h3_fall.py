"""Saved fall keyframe orbit review; descriptive checks, no 3D truth or inference."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
from h3_fall_keyframes import CASES, OUT


def foreground(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1]>45) & (hsv[:, :, 2]>35)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    assert n>1
    mask = (labels==1+np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
    return mask


def normalized(mask):
    y, x = np.where(mask)
    crop = mask[y.min():y.max()+1, x.min():x.max()+1]
    h, w = crop.shape
    scale = 224/max(h, w)
    h, w = max(1, round(h*scale)), max(1, round(w*scale))
    out = np.zeros((256, 256), np.uint8)
    out[(256-h)//2:(256-h)//2+h, (256-w)//2:(256-w)//2+w] = cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)
    return out.astype(bool)


def iou(a, b):
    return float((a & b).sum()/(a | b).sum())


def encode(path):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(path), '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path.with_suffix('.mp4'))], check=True)
    path.unlink()


def load(case):
    cap = cv2.VideoCapture(str(OUT/case/'generated.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    assert frames
    return fps, frames


def panel(case, rgb, seconds, size=(1280, 410)):
    image = Image.new('RGB', size, 'white')
    draw = ImageDraw.Draw(image)
    draw.text((12, 8), f'{case.upper()} | ORIGINAL FALL frame {CASES[case]} ({CASES[case]/24:.3f}s)', fill='black')
    draw.text((652, 8), f'H3 FROZEN-POSE ORBIT | {seconds:.2f}s into camera move', fill='black')
    for x, im in [(0, Image.open(OUT/case/'input.png').convert('RGB')), (640, Image.fromarray(rgb))]:
        im.thumbnail((640, 360))
        image.paste(im, (x+(640-im.width)//2, 28+(360-im.height)//2))
    draw.text((12, 395), 'Original view is fixed for comparison. Generated view is inferred; camera is uncalibrated.', fill='black')
    return image


def review(case):
    folder = OUT/case
    fps, frames = load(case)
    source = np.array(Image.open(folder/'input.png').convert('RGB'))
    source_mask = normalized(foreground(source))
    masks = [normalized(foreground(f)) for f in frames]
    hold_start = round(.8*(len(frames)-1))
    hold = masks[hold_start:]
    first = cv2.resize(frames[0], (source.shape[1], source.shape[0]))
    report = dict(case=case, fps=fps, frames=len(frames), duration=len(frames)/fps,
        first_source_silhouette_iou=iou(source_mask, masks[0]),
        first_source_rgb_mae=float(abs(source.astype(float)-first.astype(float)).mean()),
        late_hold_min_silhouette_iou=float(min(iou(hold[0], m) for m in hold)),
        late_hold_start_frame=hold_start,
        method='HSV S>45,V>35; 3x3 close, largest foreground component, filled contour. Longest bbox side normalized to224px and centered. Only source-first agreement and late-hold stability measured.',
        limits='Not a 3D accuracy measure; hidden geometry has no independent truth. Normalization hides translation/scale drift. Similar silhouettes cannot verify limb identities or stable markings. Camera change makes source-to-end silhouette comparison invalid.')
    (folder/'diagnostics.json').write_text(json.dumps(report, indent=2)+'\n')
    writer = cv2.VideoWriter(str(folder/'comparison.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (1280, 410))
    assert writer.isOpened()
    selected = {0, round(.35*(len(frames)-1)), round(.7*(len(frames)-1)), len(frames)-1}
    samples = []
    for i, rgb in enumerate(frames):
        im = panel(case, rgb, i/fps)
        writer.write(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
        if i in selected:
            samples.append(im.resize((960, 308)))
            mask_image = Image.fromarray(foreground(rgb)*255)
            mask_image.thumbnail((640, 360))
            mask_image.save(folder/f'mask-{i:03d}.png')
    writer.release()
    encode(folder/'comparison.avi')
    sheet = Image.new('RGB', (960, len(samples)*308), 'white')
    for i, im in enumerate(samples):
        sheet.paste(im, (0, i*308))
    sheet.save(folder/'comparison-sheet.jpg')
    paths = [Path(__file__)] + [folder/n for n in ['generated.mp4', 'result.json', 'diagnostics.json', 'comparison.mp4', 'comparison-sheet.jpg']]
    (folder/'review-hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2)+'\n')
    print(json.dumps(report, indent=2))


def combined():
    loaded = {case:load(case) for case in CASES}
    fps = 24
    assert all(v[0]==fps for v in loaded.values())
    count = min(len(v[1]) for v in loaded.values())
    writer = cv2.VideoWriter(str(OUT/'all-three.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (1280, 1230))
    assert writer.isOpened()
    for i in range(count):
        canvas = Image.new('RGB', (1280, 1230), 'white')
        for row, (case, (_, frames)) in enumerate(loaded.items()):
            canvas.paste(panel(case, frames[i], i/fps), (0, row*410))
        writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
    writer.release()
    encode(OUT/'all-three.avi')
    (OUT/'combined-review.json').write_text(json.dumps(dict(sha256=hashlib.sha256((OUT/'all-three.mp4').read_bytes()).hexdigest(),
        fps=fps, frames=count, note='Three independent static orbits played concurrently for comparison, not synchronized views of one animation.'), indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('case', choices=[*CASES, 'combined'])
    args = p.parse_args()
    combined() if args.case=='combined' else review(args.case)
