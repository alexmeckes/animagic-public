"""Isolate cross-limb skin influences using fixed saved goat motion.

This is a diagnostic, not an approved rig repair. No asset or motion is changed
on disk. The height taper is an explicit probe, not certified limb anatomy.
"""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from animagic.rig import load_rig
from animagic.stages.contact_cleanup import paw_groups
from animagic.stages.motion_quality import evaluate_mesh, load_baseline, sha256


def main():
    rig_path = Path('runs/goat-fresh/rig/rig_data.npz')
    source = next(Path('runs/goat-fresh/concepts').glob('the-mountain-goat*'))
    motion = source/'ik/all_clips.bvh'
    rig = load_rig(rig_path)
    groups = paw_groups(rig)
    weights = rig.weights.copy()
    floor = rig.verts_world[:, 2].min()
    taper = np.clip((.24-(rig.verts_world[:, 2]-floor)/rig.diag)/.12, 0, 1)
    regions = []
    for i, group in enumerate(groups):
        others = [b for j, other in enumerate(groups) if j != i for b in other['bones']]
        ids = group['collision_idx']
        weights[np.ix_(ids, others)] *= (1-taper[ids, None])
        region = {'bone': rig.bone_names[group['bone']]}
        for key in ('collision_idx', 'vert_idx'):
            selected = group[key]
            leakage = rig.weights[np.ix_(selected, others)].sum(1)
            region[key] = {'vertices': len(selected), 'cross_limb_weight_over_1pct': int((leakage > .01).sum()),
                           'max_cross_limb_weight_pct': float(leakage.max()*100)}
        regions.append(region)
    weights /= weights.sum(1, keepdims=True)
    probe = replace(rig, weights=weights)
    before = evaluate_mesh(rig, load_baseline(rig, motion), playback='one-shot')
    after = evaluate_mesh(probe, load_baseline(probe, motion), playback='one-shot')
    report = {'status': 'diagnostic_only', 'motion_unchanged': True,
              'input_hashes': {str(p): sha256(p) for p in (rig_path, motion)},
              'probe': 'Remove other-limb weights below 12% rest diagonal above floor; linearly taper to zero removal at 24%; renormalize.',
              'limitations': ['No anatomical validation of height-based regions.',
                              'No refit, GLB export, or visual acceptance; not a delivered repair.'],
              'regions': regions, 'before': before, 'probe_result': after}
    dest = Path('experiments/out/goat_diagnosis'); dest.mkdir(parents=True, exist_ok=True)
    (dest/'skin_weight_probe.json').write_text(json.dumps(report, indent=2))
    for key, q in [('before', before), ('probe', after)]:
        print(key, json.dumps({'floor': q['checks']['ground_penetration']['peak'],
                              'strain': [p['checks']['edge_strain_pct']['peak'] for p in q['paws']]}))


if __name__ == '__main__':
    main()
