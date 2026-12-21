"""Fixed-camera before/after review with a visible ground plane and GLB round-trip."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import vcache
from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.export import export_skeletal
from experiments.exp_contact_cleanup import OUT, dump, read_motion


def main(out=OUT, baseline=None, closeup=False, focus='hind'):
    folder = out/'jump'; report = json.loads((folder/'results.json').read_text())
    rig = load_rig('runs/raccoon-fresh/rig/rig_data.npz')
    review = folder/(('closeup_front' if focus == 'front' else 'closeup') if closeup else 'review'); review.mkdir(exist_ok=True)
    before_path = baseline or Path(report['old'])
    cameras = json.loads(Path('experiments/out/hard_jump/review/cameras.json').read_text())
    before, _ = read_motion(rig, before_path)
    after, _ = read_motion(rig, folder/'animation.bvh')
    roots = np.concatenate([before.t_root[:, 0], after.t_root[:, 0]])
    center_shift = (roots.min(0)+roots.max(0))/2; center_shift[2] = 0
    if closeup:
        from animagic.stages.contact_cleanup import paw_groups
        # This raccoon's hind feet lie behind the rest body's horizontal centre.
        groups = paw_groups(rig)
        ordered = sorted(groups, key=lambda g: rig.verts_world[g['vert_idx'], 1].mean())
        feet = ordered[:2] if focus == 'front' else ordered[-2:]
        paw_center = rig.verts_world[np.concatenate([g['vert_idx'] for g in feet])].mean(0)
        body_center = (rig.verts_world.min(0)+rig.verts_world.max(0))/2
        center_shift = paw_center-body_center
    for name in ['side_high', 'opposite']:
        p = cameras['cameras'][name]
        M = np.array(p['matrix_world']); M[:3, 3] += center_shift
        p['matrix_world'] = M.tolist(); p['location'] = M[:3, 3].tolist()
        for key in ['lens_mm', 'shift_x', 'shift_y']: p[key] *= 1.6 if closeup else .65
    dump(review/'cameras.json', cameras)
    videos = []; exports = {}
    for view in ['side_high', 'opposite']:
        for label, path in [('before', before_path), ('after', folder/'animation.bvh')]:
            dest = review/f'{label}_{view}'
            res = export_skeletal(Settings(preview_size=640), Path('runs/raccoon-fresh/rig/rigged.glb'), path, dest,
                camera_json=review/'cameras.json', camera_view=view, follow_root=closeup,
                preview_ground_z=float(rig.verts_world[:, 2].min()), bake_npz=dest/'bake.npz', log_dir=dest/'logs')
            exports[f'{label}_{view}'] = res; videos.append(res['preview'])
            print('Rendered', label, view, flush=True)
    dump(review/'exports.json', exports)
    exported = exports['after_side_high']
    run_script(Settings(), 'bake_vertices', input=exported['out'], out=str(review/'reimport.npz'),
               start=1, end=report['frames'], log_path=review/'reimport.log')
    expected = vcache.load(Path(exported['bake_npz']))['verts']
    actual = vcache.load(review/'reimport.npz')['verts']
    error = np.linalg.norm(expected-actual, axis=-1)
    # Also compare to Python FK/LBS, not just two Blender interpretations.
    python = vcache.load(folder/'bake.npz')['verts']
    solver_error = np.linalg.norm(expected-python, axis=-1)
    assert np.isfinite(actual).all() and error.max()/rig.diag < 1e-4
    assert solver_error.max()/rig.diag < 1e-4
    dump(review/'checks.json', dict(frames=len(actual), vertices=actual.shape[1],
        max_reimport_error_pct_diag=float(error.max()/rig.diag*100),
        max_solver_export_error_pct_diag=float(solver_error.max()/rig.diag*100),
        cameras_follow_root=closeup, ground_exported=False, baseline=str(before_path)))
    labels = Image.new('RGBA', (1280, 792), (0, 0, 0, 0)); d = ImageDraw.Draw(labels)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 20)
    for i, title in enumerate(['Previous / source side', 'Updated / source side',
                               'Previous / opposite side', 'Updated / opposite side']):
        x, y = (i%2)*640, (i//2)*396
        d.rectangle((x, y, x+639, y+35), fill='#19202a'); d.text((x+12, y+7), title, fill='white', font=font)
    labels.save(review/'labels.png')
    cmd = ['ffmpeg', '-v', 'error', '-y']
    for path in videos: cmd += ['-i', path]
    filters = ';'.join(f'[{i}:v]scale=640:360,fps=24,setsar=1,pad=640:396:0:36[v{i}]' for i in range(4))
    filters += ';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|640_0|0_396|640_396:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    cmd += ['-i', str(review/'labels.png'), '-filter_complex', filters, '-map', '[out]', '-an',
            '-c:v', 'libx264', '-crf', '18', str(review/'comparison.mp4')]
    subprocess.run(cmd, check=True)
    for name, second in [('crouch', 1), ('takeoff', 1.67), ('airborne', 2), ('landing', 3.33), ('ending', 7.6)]:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(second), '-i', str(review/'comparison.mp4'),
                        '-frames:v', '1', str(review/f'{name}.jpg')], check=True)
    print(review/'comparison.mp4', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--baseline', type=Path); p.add_argument('--closeup', action='store_true')
    p.add_argument('--focus', choices=['front', 'hind'], default='hind')
    args = p.parse_args(); main(args.out, args.baseline, args.closeup, args.focus)
