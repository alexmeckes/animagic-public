"""Small, persisted H3 experiments. Each variant permits exactly one submission."""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'experiments')]
import h3_camera_control as original

OUT = ROOT/'experiments/out/h3_camera_explore'
BASE = ROOT/'experiments/out/h3_camera_control'
VARIANTS = {'high45': ('high', 45), 'level45': ('level', 45), 'level90': ('level', 90)}
PROMPT = ('A completely motionless rigid sculpture of the exact character shown in the reference image. '
          'Preserve its exact geometry and frozen pose. Only the camera moves along the supplied trajectory. '
          'Keep the camera upright, with zero roll. The background stays featureless pure white. '
          'No floor, wall, horizon, or new objects. Do not animate or rebalance the sculpture.')


def prepare(variant):
    kind, angle = VARIANTS[variant]
    dest = OUT/variant
    dest.mkdir(parents=True, exist_ok=False)
    source = BASE if kind == 'high' else OUT/'level-reference'
    shutil.copyfile(source/'input.png', dest/'input.png')
    args = dict(prompt=PROMPT, duration=5, resolution='768P', seed=19,
                prompt_expansion_mode='balanced', enable_safety_checker=True,
                camera_trajectory=[dict(time=t, azimuth=a, elevation=0, distance=1)
                                   for t, a in [(0, 0), (.7, angle), (1, angle)]])
    original.save(dest/'arguments.json', args)
    paths = [Path(__file__), ROOT/'experiments/h3_camera_control.py',
             dest/'input.png', dest/'arguments.json', BASE/'protocol.json',
             ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb', BASE/'known_pose.npz']
    if kind == 'level':
        paths += [ROOT/'experiments/render_h3_level.py', source/'render_audit.json']
    original.save(dest/'protocol.json', dict(
        variant=variant, hypothesis=('Simpler single arc and rigid-sculpture prompt reduce camera/scene instability.' if kind=='high'
                                    else 'Level source camera reduces orbit tilt relative to elevated-source high45.' if angle==45
                                    else 'The level-source improvement survives a wider 90-degree arc.'),
        budget='One 5-second generation per variant, at most three in this exploration; inspect before each next trial.',
        hashes={str(p.relative_to(ROOT)):original.sha(p) for p in paths},
        baseline='Saved first orbit plus high45 paired with level45. Same character, known pose, rig, weights, seed, resolution.',
        changed='high45 changes trajectory and prompt together; level45 changes only rendered source camera; level90 changes only arc extent.',
        review='Inspect start/mid/end plus final hold; identity, camera roll/elevation, background, raised/standing leg, arms/head. Camera differences are not joint errors.',
        metrics='Descriptive normalized silhouette overlap against known requested yaw; no quantitative pass threshold or 3D recovery claim.',
        acceptance='Exploratory promise and solver suitability are separate. No inferred view becomes a measured pose or calibrated camera.',
        truth_source=str(source.relative_to(ROOT)), services='fal H3 camera controls plus local Blender. Existing SkinTokens rig reused; no new recovery/rig inference.'
    ))
    (dest/'workflow-review.md').write_text('Initial status: needs_review. Controlled observation experiment for existing Salvage video-driven fall. See protocol.json.\n')
    print('Prepared', variant)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'submit', 'collect'])
    parser.add_argument('variant', choices=VARIANTS)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.variant)
    else:
        original.OUT = OUT/args.variant
        getattr(original, args.stage)()
