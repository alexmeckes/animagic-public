"""Bind explicit agent review decisions to this calibration's saved artifacts."""
from pathlib import Path
import json
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibrate_dog_skintokens import ROOT, OUT, BASE, sha
from validate_skintokens_calibration import glb, images


def read(p):return json.loads(p.read_text())


assert not (OUT/'workflow-review.json').exists(),'Preserve review history'
validation=read(OUT/'validation.json');neutral=read(OUT/'neutral-export-check.json')
assert validation['engine_roundtrip']['passed'] and neutral['passed']
rig=OUT/'calibrated-rig.glb';g,_=glb(rig)
assert len(g['skins'])==1 and len(g['skins'][0]['joints'])==31 and not g.get('animations')
assert not any(p.get('targets') for m in g['meshes'] for p in m['primitives'])
assert images(rig)==images(ROOT/'assets/gen/dog_actionmesh/dog.glb')
assert sha(rig)==read(OUT/'weight-serialization.json')['corrected_sha256']
protocol=read(OUT/'protocol.json')
for path,digest in protocol['hashes'].items():assert sha(ROOT/path)==digest
scripts=['calibrate_dog_skintokens.py','test_calibrated_skintokens.py','render_skintokens_calibration_probes.py',
         'export_calibrated_skintokens_rig.py','package_skintokens_calibration.py',
         'validate_skintokens_calibration.py','preserve_calibrated_glb_weights.py','finalize_skintokens_calibration.py']
folder=OUT/'scripts';folder.mkdir(exist_ok=False)
for name in scripts:shutil.copyfile(ROOT/'experiments'/name,folder/name)
artifacts=[OUT/n for n in ['rig_data.npz','calibrated-rig.glb','calibrated-rig.blend','calibrated-rig-exporter-original.glb',
    'probes.npz','candidate-probes.npz','protocol.json','calibration-metrics.json','baseline-probes.json',
    'candidate-probes.json','frozen-motion-regressions.json','frozen-hop.npz','replay-protocol.json',
    'hinge-audit.json','probe-render-check.json','validation.json','godot-roundtrip.json',
    'neutral-export-check.json','weight-serialization.json','probe-review-quarter.jpg','probe-review-opposite.jpg']]
artifacts+=list(folder.glob('*.py'))
artifacts += [p for p in OUT.glob('comparison-*') if p.is_file()]
artifacts += list(OUT.glob('review-*.jpg'))
for path in [OUT/'hop',OUT/'hop/orientation']:
    artifacts += [p for p in path.iterdir() if p.is_file() and not p.is_symlink() and p.suffix in ['.npz','.json','.py','.glb','.blend']]
artifacts += [ROOT/'docs/reviews/dog-skintokens-calibration.md',ROOT/'docs/skintokens-rig-calibration.md',
              OUT/'godot_check/sample.gd',OUT/'godot_check/project.godot']
review=dict(date='2026-09-18',reviewer='Codex agent',user_acceptance=None,
    summary=dict(technical_status='export_and_parity_checks_passed',status='rejected',export=False,
                 retained='Neutral calibrated SkinTokens rig candidate; animated diagnostic rejected for motion and local deformation.'),
    intent='Keep original SkinTokens skeleton. Calibrate character binding before video motion fitting.',
    stages=dict(
        rig_preservation=dict(status='accepted',reason='Original 31 bone identities, hierarchy, pivots and rest surface retained exactly in rig data; neutral exported skin and weights verified.'),
        calibration=dict(status='accepted',scope='Relative probe comparison only',reason='15.3% mean regional strain improvement across40 reserved synthetic poses; all declared comparison gates pass. No claim of anatomical or complete deformation qualification.'),
        motion=dict(status='rejected',reason='Hop refit source landmark p95 worsens45.05 to49.17px; landing remains compressed and front-left paw orientation wrong.'),
        deformation=dict(status='rejected',reason='Regional improvements coexist with frame18 front-left paw strain regression and increased final hind-left collar collapse.'),
        playback=dict(status='not_checked',reason='Five samples only; no full clip, contact, loop or one-shot ending qualification.'),
        engine=dict(status='accepted',scope='Headless numeric parity only',reason='Blender andGodot reimport pass at41times/60fps with same31-bone skin; no rendered engine playback.'),
        visual=dict(status='rejected',reason='Agent inspected sixbefore/after challenge poses fromtwo sides and allfive hop poses in source/opposite views, plus full-size landing andactualrigoverlay. Improvements subtle; pose and local skin failures persist. Ordered images, not independent real-time playback review.')),
    limitations=['Dog-specific anatomy/probe profile; pivots/axes/limits not optimized or anatomically qualified.',
                 'Source annotations and camera are inferred; unknown points remain excluded.',
                 'No other-character generalization, contacts, collisions or complete animation acceptance.',
                 'Animated GLB retains tiny-weight pruning within measured skin parity; reusable neutralGLB restores exact calibrated weights.'],
    next_step='Keep calibrated binding candidate frozen; test feasible crouch/landing joint recovery on this same SkinTokens rig against known projected poses, before another uncertain-video fit.',
    baseline_hashes=protocol['hashes'],artifacts={str(p.relative_to(ROOT)):sha(p) for p in artifacts})
(OUT/'workflow-review.json').write_text(json.dumps(review,indent=2)+'\n')
check=read(OUT/'workflow-review.json')
assert all(sha(ROOT/p)==h for p,h in check['artifacts'].items())
print('Verified',len(check['artifacts']),'artifact hashes and',len(check['baseline_hashes']),'baseline hashes.')
