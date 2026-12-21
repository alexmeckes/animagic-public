"""One landing-orbit retry with deterministic canvas padding only."""
from pathlib import Path
import argparse
import json
import sys
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'experiments')]
import h3_camera_control as runner

BASE = ROOT/'experiments/out/h3_fall_keyframes/landing'
OUT = ROOT/'experiments/out/h3_landing_margin'


def prepare():
    OUT.mkdir(exist_ok=False)
    source = np.array(Image.open(BASE/'input.png').convert('RGB'))
    h, w = source.shape[:2]
    assert (w, h)==(1280, 720)
    px, py = w//4, h//4
    padded = cv2.copyMakeBorder(source, py, py, px, px, cv2.BORDER_REPLICATE)
    assert np.array_equal(padded[py:py+h, px:px+w], source)
    Image.fromarray(padded).save(OUT/'input.png')
    args = json.loads((BASE/'arguments.json').read_text())
    runner.save(OUT/'arguments.json', args)
    runner.save(OUT/'coordinate_map.json', dict(
        source_size=[w, h], padded_size=[padded.shape[1], padded.shape[0]],
        border=[px, py, px, py], source_to_padded=[[1, 0, px], [0, 1, py], [0, 0, 1]],
        original_pixels_identical=True, method='Edge replication outside the original image only; no resampling, new geometry or altered character pixels.',
        output_map='For a generated frame W,H, source pixel center maps to ((u+320+.5)*W/1920-.5, (v+180+.5)*H/1080-.5) at the initial view only.',
        limitation='Larger canvas lowers character sampling resolution at fixed output resolution. Edge extension is a framing prior, not observed new floor geometry.'))
    paths = [Path(__file__), ROOT/'experiments/h3_camera_control.py', BASE/'protocol.json',
             BASE/'input.png', BASE/'arguments.json', BASE/'generated.mp4', OUT/'input.png',
             OUT/'arguments.json', OUT/'coordinate_map.json', ROOT/'experiments/out/salvage_landmark_fall/annotations.json']
    runner.save(OUT/'protocol.json', dict(
        path='Novel-motion video reconstruction; landing view framing and 2D arm correspondence',
        hashes={str(p.relative_to(ROOT)):runner.sha(p) for p in paths},
        hypothesis='A 50 percent wider/taller canvas removes landing-hand clipping while retaining trackable arm identities.',
        budget='One 5-second fal generation; same seed19, prompt,768P and negative45degree arc as original landing. No retries or animation fit.',
        change='Input canvas only: 320px horizontal and180px vertical edge padding per side.',
        acceptance='Framing: no saturated foreground within2px of any output border, plus visual hands/pose review. Correspondence: compare locally tracked visible source arm landmarks with independent sampled-frame annotations; absent shoulder or hidden leg remains unknown.',
        correspondence='Pyramidal LK with forward/backward checks, foreground and boundary tests; check coarse hand/wrist/elbow/near-shoulder identities at independent sampled frames. Optical flow stability alone is not anatomical or 3D verification.',
        limits='Source labels are approximate 2D anatomy; anatomical L/R is inherited from the source camera assumption. Far shoulder is not annotated and cannot become observed by extrapolation. No calibrated novel-view geometry or synchronized animation.',
        services='One fal H3 camera orbit, local padding/coverage/2D correspondence audit. No new SkinTokens, neural motion recovery, remote tracking, 3D fitting or engine export.'))
    (OUT/'workflow-review.md').write_text('Initial status: needs_review. Frozen landing padding/correspondence trial; prior cropped candidate remains rejected.\n')
    preview = Image.fromarray(padded)
    preview.thumbnail((960, 540))
    preview.save(OUT/'input-preview.jpg')
    print('Padded input prepared; original pixels preserved exactly')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'submit', 'collect'])
    args = p.parse_args()
    if args.stage=='prepare':
        prepare()
    else:
        runner.OUT = OUT
        getattr(runner, args.stage)()
