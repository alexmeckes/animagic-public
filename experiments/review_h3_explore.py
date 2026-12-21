"""Describe and visualize a saved H3 small-arc experiment without inference."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
from review_h3_camera_control import foreground, normalize, iou, truth_rgb
from h3_camera_explore import VARIANTS, OUT


def main(variant):
    folder = OUT/variant
    protocol = json.loads((folder/'protocol.json').read_text())
    truth = ROOT/protocol['truth_source']/'truth'
    args = json.loads((folder/'arguments.json').read_text())
    ref = {a: truth_rgb(truth/f'{a:+04d}.png') for a in range(-180, 180, 15)}
    masks = {a: normalize((np.array(Image.open(truth/f'{a:+04d}.png'))[:, :, 3]>127).astype(np.uint8)) for a in ref}
    cap = cv2.VideoCapture(str(folder/'generated.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    assert frames
    expected = VARIANTS[variant][1]
    trajectory = args['camera_trajectory']
    writer = cv2.VideoWriter(str(folder/'review.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (1280, 440))
    assert writer.isOpened()
    rows, sheets, normalized = [], [], []
    sample_ids = {0, round(.35*(len(frames)-1)), round(.7*(len(frames)-1)), len(frames)-1}
    for i, rgb in enumerate(frames):
        frac = i/(len(frames)-1)
        yaw = float(np.interp(frac, [v['time'] for v in trajectory], [v['azimuth'] for v in trajectory]))
        a = int(round(yaw/15)*15)
        m = normalize(foreground(rgb))
        normalized.append(m)
        scores = {b:iou(m, mask) for b, mask in masks.items()}
        best = max(scores, key=scores.get)
        rows.append(dict(frame=i, seconds=i/fps, requested_yaw=yaw,
                         expected_bank_iou=scores[a], best_bank_iou=scores[best], best_bank_yaw=best))
        canvas = Image.new('RGB', (1280, 440), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 10), f'FAL H3 | {variant} | {i/fps:.2f}s', fill='black')
        draw.text((656, 10), f'EXACT FROZEN POSE | requested relative yaw, sampled: {a:+d} degrees', fill='black')
        for x, im in [(0, Image.fromarray(rgb)), (640, ref[a])]:
            im = im.copy()
            im.thumbnail((640, 360))
            canvas.paste(im, (x+(640-im.width)//2, 35+(360-im.height)//2))
        draw.text((16, 411), 'Known render uses world-up orbit. Generated camera is uncalibrated; mismatch can include camera and geometry.', fill='black')
        writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
        if i in sample_ids:
            sheets.append(canvas.resize((960, 330)))
    writer.release()
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(folder/'review.avi'), '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(folder/'comparison.mp4')], check=True)
    (folder/'review.avi').unlink()
    sheet = Image.new('RGB', (960, 330*len(sheets)), 'white')
    for i, im in enumerate(sheets):
        sheet.paste(im, (0, 330*i))
    sheet.save(folder/'comparison-sheet.jpg')
    hold = normalized[round(.8*(len(frames)-1)):]
    diagnostics = dict(
        variant=variant, fps=fps, frame_count=len(frames), duration=len(frames)/fps,
        method='Same min-RGB145 foreground and normalized silhouette diagnostic as original control; requested yaw sampled in15-degree bank, no calibrated extrinsics. Descriptive, not 3D error or acceptance threshold.',
        median_expected_yaw_iou=float(np.median([r['expected_bank_iou'] for r in rows])),
        last_expected_yaw_iou=rows[-1]['expected_bank_iou'],
        last_best_bank_yaw=rows[-1]['best_bank_yaw'],
        hold_min_iou_to_first=float(min(iou(hold[0], m) for m in hold)),
        limit='A matching silhouette cannot identify hidden anatomy, camera calibration, or joint angles. Hold metric excludes first10 percent of requested hold and hides translation/scale drift.',
        samples=rows)
    (folder/'diagnostics.json').write_text(json.dumps(diagnostics, indent=2)+'\n')
    paths = [Path(__file__), ROOT/'experiments/review_h3_camera_control.py'] + [folder/n for n in ['comparison.mp4', 'comparison-sheet.jpg', 'generated.mp4', 'diagnostics.json', 'result.json']]
    (folder/'review-hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2)+'\n')
    print(json.dumps({k:v for k,v in diagnostics.items() if k!='samples'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('variant', choices=VARIANTS)
    main(p.parse_args().variant)
