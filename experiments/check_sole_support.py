"""Compare all four paw shapes and sole support without fitting another motion."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import paw_groups
from experiments.exp_contact_cleanup import read_motion, dump

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, default=Path('experiments/out/sole_support_guarded'))
out = p.parse_args().out
rig = load_rig('runs/raccoon-fresh/rig/rig_data.npz')
meta = json.loads((out/'jump/results.json').read_text())
dom = rig.weights.argmax(1)
edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0,1]], rig.faces[:, [1,2]], rig.faces[:, [2,0]]]), axis=1), axis=0)
report = {'interpretation': 'Sole spread and edge-length changes are geometric proxies, not animation ground truth.', 'cases': {}}
for label, path in [('input', Path(meta['baseline'])),
                    ('previous', Path('experiments/out/paw_deformation_v2/jump/animation.bvh')),
                    ('updated', out/'jump/animation.bvh')]:
    motion, fps = read_motion(rig, path)
    v = motion_vertices(rig, motion.R_world, motion.t_root)
    if label == 'input': seed = v
    stats = {}
    for g in paw_groups(rig):
        center = rig.verts_world[g['vert_idx']].mean(0)
        name = ('front' if center[1] < 0 else 'hind')+('_positive_x' if center[0] > 0 else '_negative_x')
        terminal = [b for b in g['sole_bones'] if not np.any(rig.parents == b)]
        ix = np.flatnonzero(np.isin(dom, terminal))
        z = rig.verts_world[ix, 2]; ix = ix[z <= z.min()+.006*rig.diag]
        e = edges[np.isin(dom[edges], g['sole_bones']).all(1)]
        rest = np.linalg.norm(rig.verts_world[e[:,0]]-rig.verts_world[e[:,1]], axis=-1)
        e = e[rest > rig.diag*1e-5]; rest = rest[rest > rig.diag*1e-5]
        lengths = np.linalg.norm(v[:, e[:,0]]-v[:, e[:,1]], axis=-1)
        base = np.linalg.norm(seed[:, e[:,0]]-seed[:, e[:,1]], axis=-1)
        ratio = lengths/rest
        stats[name] = {'sole_points': len(ix), 'edge_change_from_input_rms': float(np.sqrt(np.mean((lengths/base-1)**2))),
                       'edge_rest_ratio_p01_p99': np.percentile(ratio, [1,99]).tolist(),
                       'frames': {str(f): {'sole_height_spread_pct_diag': float(np.ptp(v[f, ix, 2])/rig.diag*100),
                                          'edge_rest_ratio_p01_p99': np.percentile(ratio[f], [1,99]).tolist()}
                                  for f in [24,40,48,68,80,170]}}
    delta = v[45:54]-seed[45:54]; delta -= delta.mean(1, keepdims=True)
    report['cases'][label] = {'feet': stats, 'airborne_shape_max_difference_pct_diag': float(np.linalg.norm(delta, axis=-1).max()/rig.diag*100)}
dump(out/'all_paws.json', report)
print(json.dumps(report, indent=2))
