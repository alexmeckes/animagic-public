"""One frozen H3 orbit each for three original Salvage fall frames."""
from pathlib import Path
import argparse
import json
import sys
import cv2
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'experiments')]
import h3_camera_control as runner

OUT = ROOT/'experiments/out/h3_fall_keyframes'
SOURCE = ROOT/'experiments/out/salvage_goofy_fall/reference.mp4'
CASES = {'reach': 38, 'landing': 53, 'settled': 90}
PROMPT = ('A completely motionless rigid sculpture of the exact character shown in the reference image. '
          'Preserve its exact frozen pose, surface colors and markings, and existing ground contacts. '
          'Only the camera moves along the supplied trajectory. Keep the camera upright, with zero roll. '
          'Preserve the existing plain background and ground surface. No new objects. '
          'Do not animate, straighten, stand up, or rebalance the sculpture.')


def prepare():
    OUT.mkdir(exist_ok=False)
    cap = cv2.VideoCapture(str(SOURCE))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert fps == 24 and n >= max(CASES.values())+1
    sheet = Image.new('RGB', (1280, 3*385), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (case, frame) in enumerate(CASES.items()):
        dest = OUT/case
        dest.mkdir()
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, bgr = cap.read()
        assert ok
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        im.save(dest/'input.png')
        preview = im.copy()
        preview.thumbnail((1280, 360))
        sheet.paste(preview, ((1280-preview.width)//2, i*385+25))
        draw.text((16, i*385+8), f'{case}: source frame {frame}, {frame/fps:.4f}s. Original pixels, no leveling or recoloring.', fill='black')
        args = dict(prompt=PROMPT, duration=5, resolution='768P', seed=19,
                    prompt_expansion_mode='balanced', enable_safety_checker=True,
                    camera_trajectory=[dict(time=t, azimuth=a, elevation=0, distance=1)
                                       for t, a in [(0, 0), (.7, -45), (1, -45)]])
        runner.save(dest/'arguments.json', args)
        paths = [Path(__file__), ROOT/'experiments/h3_camera_control.py', SOURCE,
                 dest/'input.png', dest/'arguments.json',
                 ROOT/'experiments/out/h3_camera_explore/level45/protocol.json',
                 ROOT/'experiments/out/salvage_landmark_fall/annotations.json']
        runner.save(dest/'protocol.json', dict(
            path='Novel-motion video reconstruction; generated-view observation preflight',
            case=case, source_frame=frame, source_fps=fps, source_seconds=frame/fps,
            hashes={str(p.relative_to(ROOT)):runner.sha(p) for p in paths},
            hypothesis='A short rigid-scene orbit can preserve the actual fall pose while revealing useful additional limb views.',
            budget='Exactly one 5-second request per selected frame, three total; no resampling for nicer results, no recovery or fitting.',
            baseline='Original source pixels and prior known-pose H3 controls; original elevated camera and tracking colors retained.',
            changes='Apply to actual fall stills. Negative45 degree arc aims toward the front to expose arms, relative sign based on prior positive-yaw controls. Prompt preserves existing floor and tracking colors instead of requiring white void.',
            conditioning_limit='Existing source camera cannot be leveled without geometry. This tests transfer to the original elevated, tracking-textured source, not replication of level-control conditions.',
            observed='Selected native source frame and approximate pre-existing visible anatomical annotations.',
            unknown='True hidden 3D pose, actual generated camera calibration, side identity in disocclusions, exact floor and contact geometry.',
            evaluation='Inspect start/mid/endpoint/final hold: full-body pose, arm chain separation, each boot, head/torso, contacts, markings, camera tilt and hold drift. Preserve regional failures. No ground-truth novel-view IoU is available.',
            metrics='Descriptive source-to-first-frame agreement and late-hold foreground shape drift, with segmentation overlays. No numeric quality threshold; stable invented geometry cannot pass reconstruction.',
            acceptance='Retain useful pose hypotheses separately from accepted observations. Additional visible hands are not automatically verified arm chains. Three separate static orbits are not synchronized animation views.',
            services='Three fal H3 camera-controls requests plus local frame extraction/review. No new SkinTokens, MoCapAnything, CoTracker, RunPod or Blender fit/export.'
        ))
        (dest/'workflow-review.md').write_text('Initial status: needs_review. Novel-motion source-visibility trial on existing Salvage fall. See protocol.json.\n')
    sheet.save(OUT/'selected-source-frames.jpg')
    runner.save(OUT/'experiment.json', dict(cases=CASES, source=str(SOURCE.relative_to(ROOT)),
        source_sha256=runner.sha(SOURCE), source_fps=fps, source_frames=n,
        total_budget='Three 5-second outputs, one per frame. No additional generations or downstream reconstruction in this trial.'))
    print('Prepared three original fall frames')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'submit', 'collect'])
    p.add_argument('case', nargs='?', choices=CASES)
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        assert args.case is not None
        runner.OUT = OUT/args.case
        getattr(runner, args.stage)()
