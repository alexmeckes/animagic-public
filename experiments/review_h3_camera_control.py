"""Local diagnostics for the frozen one-call H3 orbit; never submits inference."""
from pathlib import Path
import hashlib
import json
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/out/h3_camera_control'


def foreground(rgb):
    # This white/gray-background control only; not a general matting method.
    mask = (rgb.min(axis=2) < 145).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    assert n > 1
    mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
    return mask


def normalize(mask):
    y, x = np.where(mask)
    crop = mask[y.min():y.max()+1, x.min():x.max()+1]
    h, w = crop.shape
    # Height-only isotropic scaling plus translation; no rotation or stretching.
    w2 = round(w * 224 / h)
    assert w2 <= 320
    out = np.zeros((256, 320), np.uint8)
    out[16:240, (320-w2)//2:(320-w2)//2+w2] = cv2.resize(crop, (w2, 224), interpolation=cv2.INTER_NEAREST)
    return out.astype(bool)


def iou(a, b):
    return float((a & b).sum() / (a | b).sum())


def truth_rgb(path):
    im = Image.open(path).convert('RGBA')
    bg = Image.new('RGBA', im.size, 'white')
    bg.alpha_composite(im)
    return bg.convert('RGB')


def main():
    cap = cv2.VideoCapture(str(OUT / 'generated.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    assert frames
    refs = {a: truth_rgb(OUT / f'truth/{a:+04d}.png') for a in range(-180, 180, 15)}
    masks = {a: normalize((np.array(Image.open(OUT / f'truth/{a:+04d}.png'))[:, :, 3] > 127).astype(np.uint8)) for a in refs}
    source = normalize(foreground(np.array(Image.open(OUT / 'input.png'))))
    rows = []
    for i, rgb in enumerate(frames):
        m = normalize(foreground(rgb))
        scores = {a: iou(m, b) for a, b in masks.items()}
        best = max(scores, key=scores.get)
        rows.append(dict(frame=i, seconds=i/fps, bank_yaw=best,
                         bank_silhouette_iou=scores[best], source_silhouette_iou=iou(m, source)))
    report = dict(
        fps=fps, frames=len(frames), frame_duration_seconds=len(frames)/fps,
        method='Post-output descriptive diagnostic, not a predeclared quantitative acceptance gate. Foreground min RGB <145, largest component, filled contour. Uniform height scaling to224 and bbox centering. Maximum silhouette IoU over24 exact yaw views, fixed30degree elevation, no roll fitting.',
        limits='Best silhouette yaw is not camera calibration; front/back ambiguity, elevation, roll, perspective and geometry all affect it. Scores do not measure 3D joint accuracy or validate hidden limbs.',
        median_bank_iou=float(np.median([r['bank_silhouette_iou'] for r in rows])),
        minimum_bank_iou=min(rows, key=lambda r:r['bank_silhouette_iou']),
        first_source_iou=rows[0]['source_silhouette_iou'],
        last_source_iou=rows[-1]['source_silhouette_iou'],
        samples=rows,
    )
    (OUT / 'diagnostics.json').write_text(json.dumps(report, indent=2)+'\n')
    # Requested relative yaw is an illustrative reference, not measured fal pose.
    # The discrete bank intentionally avoids implying an exact calibrated match.
    trajectory = json.loads((OUT / 'arguments.json').read_text())['camera_trajectory']
    times = [v['time'] for v in trajectory]
    angles = [v['azimuth'] for v in trajectory]
    writer = cv2.VideoWriter(str(OUT / 'comparison.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (1280, 440))
    assert writer.isOpened()
    sheets = []
    sample_ids = {0, 36, 54, 78, 106, len(frames)-1}
    for i, rgb in enumerate(frames):
        requested = float(np.interp(i / (len(frames)-1), times, angles))
        angle = int(round(requested / 15) * 15)
        angle = (angle + 180) % 360 - 180
        canvas = Image.new('RGB', (1280, 440), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 10), 'FAL H3 MAX | generated camera orbit', fill='black')
        draw.text((656, 10), f'KNOWN FROZEN POSE | requested yaw, sampled every 15 deg: {angle:+d}', fill='black')
        for x, im in [(0, Image.fromarray(rgb)), (640, refs[angle])]:
            im = im.copy()
            im.thumbnail((640, 360))
            canvas.paste(im, (x+(640-im.width)//2, 35+(360-im.height)//2))
        draw.text((16, 408), f'{i/fps:.2f}s | Reference assumes relative yaw; generated camera is uncalibrated. This is a view-control diagnostic, not joint error.', fill='black')
        writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
        if i in sample_ids:
            sheets.append(canvas.resize((960, 330)))
    writer.release()
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(OUT/'comparison.avi'), '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(OUT/'comparison.mp4')], check=True)
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(OUT/'comparison.mp4'), '-vf', 'setpts=2*PTS', '-an', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(OUT/'comparison-slow.mp4')], check=True)
    (OUT/'comparison.avi').unlink()
    sheet = Image.new('RGB', (960, 330*len(sheets)), 'white')
    for i, im in enumerate(sheets):
        sheet.paste(im, (0, 330*i))
    sheet.save(OUT/'comparison-sheet.jpg')
    # Source-return overlay, measured separately from the orbit/camera mismatch.
    a = source
    b = normalize(foreground(frames[-1]))
    rgb = np.full((256, 320, 3), 255, np.uint8)
    rgb[a] = (30, 170, 230)
    rgb[b] = (230, 70, 150)
    rgb[a & b] = (70, 70, 70)
    Image.fromarray(rgb).save(OUT/'return-silhouette.png')
    paths = [Path(__file__), OUT/'diagnostics.json', OUT/'generated.mp4', OUT/'comparison.mp4', OUT/'comparison-slow.mp4', OUT/'comparison-sheet.jpg', OUT/'return-silhouette.png', OUT/'result.json']
    (OUT/'review-hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'}, indent=2))


if __name__ == '__main__':
    main()
