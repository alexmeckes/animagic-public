"""Seal the reviewed flat-floor spider candidate and package its actual assets."""
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'experiments/out/spider_walk_v2/game-walk'
S = D / 'smooth'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

protocol = json.loads((D / 'protocol.json').read_text())
for name, expected in protocol['hashes'].items():
    assert sha(Path(name)) == expected, f'Frozen input changed: {name}'
baseline = D.parent / 'video-guided/agent-finish/refined'
old_review = json.loads((baseline / 'delivery/visual-review.json').read_text())
for name, expected in old_review['hashes'].items():
    assert sha(baseline.parent / name) == expected, f'Baseline changed: {name}'
assert sha(S / 'spider-walk.glb') == sha(S / 'godot-preview/spider-walk.glb')

rig = np.load(S / 'skintokens/calibrated/reimported-rig.npz')
vertices, faces = rig['verts_world'], rig['faces']
poses = np.load(S / 'fit/reference120.npy')
edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=-1)
valid = lengths > 1e-7
edges, lengths = edges[valid], lengths[valid]
ratios = np.linalg.norm(poses[:, edges[:, 0]] - poses[:, edges[:, 1]], axis=-1) / lengths
strain = dict(samples=len(poses), fps=120, edge_ratio_p99=float(np.quantile(ratios, .99)), edge_ratio_max=float(ratios.max()), method='Blender skeletal reference; actual GLB and Godot parity checked separately at the same 221 times.')
strain['passed'] = bool(strain['edge_ratio_p99'] < protocol['gates']['edge_ratio_p99_max'] and strain['edge_ratio_max'] < protocol['gates']['edge_ratio_max'])
assert strain['passed'], strain
(S / 'delivery/deformation.json').write_text(json.dumps(strain, indent=2) + '\n')
contact = json.loads((S / 'delivery/contact-loop-engine.json').read_text())
assert all(contact['gates'].values())
for report in ['delivery/roundtrip.json', 'godot_check/parity.json']:
    assert json.loads((S / report).read_text())['passed']

readme = '''# Spider planted walk — assisted candidate

Original mesh/materials and calibrated 43-bone SkinTokens skeleton. One in-place
skeletal animation, no morph animation. Duration 1.833333 seconds; 60 fps keys.
Enable looping in your engine. Travel at 0.234417 units/second at 1x playback for
the included scale (asset width approximately 1 unit); scale speed with model
scale and playback speed. Godot forward is +Z. The preview applies travel
externally; the GLB itself stays in place.

Open godot-preview/project.godot in Godot 4.7 and run. Space pauses, R restarts,
Up/Down adjust matched playback/travel speed. The preview resets after 12 cycles.
The Blender file is also included for editing.

Provenance: source-derived stepping pattern with agent-authored stance timing,
stride, swing lift, planted sole targets and periodic interpolation. These are
gameplay edits, not recovered ground-truth video contacts. No new GPU service.

Flat-floor contact, seam, deformation and actual export checks pass on this case.
Maximum measured stance drift is 0.000400 units; slight surface/floor overlap
remains (minimum -0.001817 units). No uneven terrain, turning, transition blending
or physical stability qualification. Source fidelity and normal-speed aesthetic
acceptance remain separate from numerical checks. User acceptance is unset.
See the included review and reports for evidence and limitations.
'''
(S / 'README.md').write_text(readme)
files = ['spider-walk.glb', 'spider-walk.blend', 'spider-game-walk.mp4', 'spider-game-walk.gif',
         'spider-loop-source-and-rig.mp4', 'README.md', 'interpolation.json',
         'delivery/roundtrip.json', 'delivery/contact-loop-engine.json', 'delivery/deformation.json',
         'godot_check/parity.json', 'delivery/engine-cycle-review.jpg', 'delivery/engine-seams-review.jpg',
         'delivery/skeleton-projections.json']
files += [f'delivery/poses-{i:02d}.jpg' for i in (0, 12, 24, 36)]
files += [f'godot-preview/{name}' for name in ('project.godot', 'main.tscn', 'main.gd', 'cycle.json', 'spider-walk.glb')]
review = dict(reviewer='Codex agent', status='reviewed_flat_ground_loop_candidate', technical_status='passed_scoped_checks',
              qualified=False, user_acceptance=None,
              coverage=dict(blender_frames=45, blender_views=['front', 'back'], engine_cycle_frames=list(range(0,55,5)),
                            engine_seam_frames=[51,52,53,54,55,56,57,58,106,107,108,109,110,111,112,113],
                            skeleton_overlay_frame=18, engine_rendered_cycles=3, continuous_normal_speed_playback_watched=False),
              findings=['Intact mesh in reviewed opposing-view poses and engine cycle/seam sheets.',
                        'Measured contact and seam checks pass on actual imported skeletal output.',
                        'Foot planting is authored assistance; resemblance to source is not exact motion recovery.'],
              limitations=['Small residual floor penetration.', 'Flat floor and one spider only; no turning, terrain or transition tests.',
                           'Ordered frames reviewed; continuous normal-speed aesthetic acceptance is pending.'],
              hashes={name: sha(S / name) for name in files})
(S / 'delivery/visual-review.json').write_text(json.dumps(review, indent=2) + '\n')
review_doc = ROOT / 'docs/reviews/spider-game-walk.md'
with zipfile.ZipFile(S / 'spider-walk-game-test.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in files + ['delivery/visual-review.json']:
        archive.write(S / name, 'spider-walk/' + name)
    archive.write(review_doc, 'spider-walk/REVIEW.md')
manifest = dict(selected='smooth', summary=dict(technical_status='passed_scoped_checks', status='diagnostic', export=False,
                                               diagnostic_export_created=True, user_acceptance=None),
                preserved_baseline_hashes_valid=True, frozen_protocol_hashes_valid=True,
                review_sha256=sha(S / 'delivery/visual-review.json'), bundle_sha256=sha(S / 'spider-walk-game-test.zip'),
                note='Numeric flat-floor gates pass; final qualification awaits continuous visual/action acceptance. No defaults promoted.')
(D / 'workflow-review.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(dict(strain=strain, frozen_inputs_unchanged=True, bundle=str(S / 'spider-walk-game-test.zip')), indent=2))
