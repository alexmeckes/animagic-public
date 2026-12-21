"""Repeat export-side and target-engine checks for a conditioned Salvage run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np

from animagic import vcache
from animagic.rig import load_rig
from experiments.build_salvage_hermite import build
from experiments.evaluate_salvage_godot import evaluate
from experiments.package_salvage_godot import package


def main(out: Path, render=False):
    out = out.resolve()
    godot = shutil.which('godot')
    if not godot: raise RuntimeError('Godot is required for target-engine qualification')
    scripts = Path(__file__).resolve().parent
    probe = out/'godot_probe'; probe.mkdir(exist_ok=True)
    (probe/'project.godot').write_text('config_version=5\n')
    base = [godot, '--headless', '--path', str(probe), '--script', str(scripts/'sample_salvage_godot.gd'), '--', str(out/'animated.glb')]
    subprocess.run(base+[str(out/'native_tracks.json'), '72', '72', 'export_tracks'], check=True)
    build(out/'native_tracks.json', out/'hermite.json')
    reports = {}
    rig = load_rig(out/'rig_data.npz')
    expected = vcache.load(out/'quality/glb_reimport.npz')['verts']
    for rate in [144, 288]:
        binary = out/f'hermite_{rate}.bin'
        subprocess.run(base+[str(binary), str(rate), '72', 'hermite', str(out/'hermite.json')], check=True)
        evaluate(out, binary)
        actual = vcache.load(binary.with_suffix('.npz'))['verts'][::rate//72]
        error = float(np.linalg.norm(actual-expected, axis=-1).max()/rig.diag*100)
        if error > .01: raise ValueError('Target-engine saved poses differ from the exported motion')
        report = json.loads(binary.with_suffix('.qualification.json').read_text())
        reports[str(rate)] = {'status': report['status'], 'failed_checks': report['failed_checks'],
                              'key_pose_error_pct_diag': error,
                              'report': binary.with_suffix('.qualification.json').name}
    package(out)
    if render:
        movie = out/'godot_preview/run.avi'
        subprocess.run([godot, '--path', str(out/'godot_preview'), '--write-movie', str(movie),
                        '--fixed-fps', '60', '--quit-after', '630', '--', '--capture'], check=True)
        (out/'review').mkdir(exist_ok=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(movie), '-an', '-c:v', 'libx264',
                        '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out/'review/godot_run.mp4')], check=True)
    paths = [out/'animated.glb', out/'rigged.glb', out/'run.bvh', out/'hermite.json',
             out/'godot_preview/salvage_hermite_player.gd', out/'godot_preview/review.gd',
             out/'godot_preview/main.tscn', out/'godot_preview/project.godot', out/'godot_preview/run.json']
    numeric_status = 'passed_target_engine_checks' if all(r['status']=='passed_target_engine_checks' for r in reports.values()) else 'needs_review'
    manifest = {'status': 'needs_visual_review' if numeric_status == 'passed_target_engine_checks' else 'needs_review',
        'numeric_status': numeric_status,
        'reports': reports, 'sha256': {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'delivery': 'godot_preview/project.godot',
        'contract': 'Use the bundled periodic player and declared actor velocity. Plain GLB interpolation remains unqualified.',
        'visual_review': 'Review actual Godot capture and cuff close-ups; numeric checks do not certify appearance or self-intersection.'}
    decision_path = out/'visual_decision.json'
    if decision_path.exists():
        decision = json.loads(decision_path.read_text())
        if decision.get('asset_sha256') == manifest['sha256']['animated.glb']:
            manifest['visual_decision'] = decision
            if decision.get('status') == 'rejected':
                manifest['status'] = 'rejected_visual_quality'
    (out/'delivery_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--render',action='store_true')
    args=p.parse_args();main(args.out,args.render)
