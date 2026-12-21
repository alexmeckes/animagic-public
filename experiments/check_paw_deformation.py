"""Measure cleanup-induced hind-paw skin strain; no new fitting or cloud work."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import paw_groups
from animagic.stages.ik import params_from_result
from experiments.exp_contact_cleanup import read_motion, dump

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, default=Path('experiments/out/paw_deformation_v2'))
out = p.parse_args().out
rig = load_rig('runs/raccoon-fresh/rig/rig_data.npz')
meta = json.loads((out/'jump/results.json').read_text())
groups = sorted(paw_groups(rig), key=lambda g: rig.verts_world[g['vert_idx'], 1].mean())[-2:]
bones = [b for g in groups for b in g['sole_bones']]
edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]]), axis=1), axis=0)
dom = rig.weights.argmax(1)
edges = edges[np.isin(dom[edges], bones).all(1)]
rest = np.linalg.norm(rig.verts_world[edges[:, 0]]-rig.verts_world[edges[:, 1]], axis=-1)
edges = edges[rest > rig.diag*1e-5]; rest = rest[rest > rig.diag*1e-5]
report = {'interpretation': 'Edge-length ratios measure skin strain, not independent animation ground truth.',
          'hind_paw_bones': [rig.bone_names[b] for b in bones], 'edge_count': len(edges), 'cases': {}}
for label, path in [('input', Path(meta['baseline'])),
                    ('previous', Path('experiments/out/contact_cleanup/jump/animation.bvh')),
                    ('updated', out/'jump/animation.bvh')]:
    motion, fps = read_motion(rig, path)
    verts = motion_vertices(rig, motion.R_world, motion.t_root)
    aa, _ = params_from_result(rig, motion.R_world, motion.t_root)
    lengths = np.linalg.norm(verts[:, edges[:, 0]]-verts[:, edges[:, 1]], axis=-1)
    if label == 'input': seed_lengths, seed_aa, seed_verts = lengths, aa, verts
    ratio = lengths / rest
    result = {'edge_rest_ratio_p01_p99': np.percentile(ratio, [1, 99]).tolist(),
              'edge_change_from_input_rms': float(np.sqrt(np.mean((lengths/seed_lengths-1)**2))),
              'frames': {str(f): np.percentile(ratio[f], [1, 99]).tolist() for f in [24, 40, 44, 48, 54, 60, 68, 76]}}
    # The branch remains airborne from frames 45 through 53; root travel may
    # differ, so compare after removing each motion's global translation.
    delta = verts[45:54]-seed_verts[45:54]
    delta -= delta.mean(1, keepdims=True)
    result['airborne_shape_max_difference_pct_diag'] = float(np.linalg.norm(delta, axis=-1).max()/rig.diag*100)
    relative = (Rotation.from_rotvec(seed_aa.reshape(-1, 3)).inv()*Rotation.from_rotvec(aa.reshape(-1, 3))).magnitude().reshape(len(aa), -1)
    result['max_hind_paw_correction_deg'] = float(np.rad2deg(relative[:, bones]).max())
    report['cases'][label] = result
dump(out/'deformation.json', report)
print(json.dumps(report, indent=2))
