"""Compare actual-export surfaces and preserved motion contracts for the trial."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from animagic import vcache
from animagic.rig import load_rig
from animagic.stages.motion_quality import sha256
from experiments.refit_salvage_balance import CHAR, OUT, SOURCE, dump


def main():
    rig = load_rig(CHAR/'rig/rig_data.npz')
    edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]],
                                              rig.faces[:, [2, 0]]]), axis=1), axis=0)
    regions, arm_bones, distal = {}, [], []
    for side in 'LR':
        for part, name in [('arm', 'Upperarm'), ('leg', 'Thigh'), ('hand', 'HandRepair')]:
            bones = {rig.bone_names.index(side+'_'+name)}
            for b, p in enumerate(rig.parents):
                if p in bones:
                    bones.add(b)
            ids = np.flatnonzero(np.isin(rig.weights.argmax(1), list(bones)))
            e = edges[np.isin(edges, ids).all(1)]
            length = np.linalg.norm(rig.verts_world[e[:, 0]]-rig.verts_world[e[:, 1]], axis=-1)
            keep = length > rig.diag*1e-6
            regions[side+'_'+part] = (e[keep], length[keep])
            if part == 'arm':
                arm_bones += sorted(bones)
        distal.append(np.flatnonzero(np.isin(rig.weights.argmax(1), [rig.bone_names.index(side+n)
                      for n in ['_ForearmRepair', '_HandRepair']])))
    report = {}
    caches = {}
    for path in [SOURCE, OUT]:
        c = vcache.load(path/'quality/glb_reimport.npz')
        v = vcache.to_zup(c['verts'], c['up'])
        caches[path.name] = v
        q = json.loads((path/'quality/report.json').read_text())['artifacts']['glb']
        values = {'regions': {}, 'checks': {n: {k: z for k, z in t.items()
                  if k in ['passed', 'peak', 'threshold']} for n, t in q['checks'].items()}}
        for name, (e, length) in regions.items():
            strain = np.abs(np.linalg.norm(v[:, e[:, 0]]-v[:, e[:, 1]], axis=-1)/length-1)*100
            values['regions'][name] = {'peak_pct': float(strain.max()),
                'max_frame_p95_pct': float(np.percentile(strain, 95, axis=1).max())}
            if path != SOURCE:
                before = caches[SOURCE.name]
                original = np.abs(np.linalg.norm(before[:, e[:, 0]]-before[:, e[:, 1]], axis=-1)/length-1)*100
                values['regions'][name]['peak_added_absolute_strain_pct_points'] = float(np.maximum(strain-original, 0).max())
        values['paws'] = [{'bone': p['bone'], 'checks': {n: {k: z for k, z in t.items()
                           if k in ['passed', 'peak', 'threshold']} for n, t in p['checks'].items()}}
                         for p in q['paws']]
        body_bones = [rig.bone_names.index(n) for n in ['Hip', 'Waist', 'Spine01', 'Spine02']]
        body = np.flatnonzero(np.isin(rig.weights.argmax(1), body_bones) & (rig.weights[:, arm_bones].sum(1)<1e-6))
        penetration = np.zeros((len(v), 2))
        for frame in range(round(float(c['fps'])), len(v)):
            h = ConvexHull(v[frame, body]).equations
            for side, ids in enumerate(distal):
                distance = (v[frame, ids]@h[:, :3].T+h[:, 3]).max(1)
                penetration[frame, side] = np.maximum(-distance, 0).max()
        values['distal_arm_convex_torso_proxy_penetration'] = penetration.max(0).tolist()
        report[path.name] = values
    old, new = np.load(SOURCE/'solve.npz'), np.load(OUT/'solve.npz')
    def local(R):
        return np.stack([R[:, b] if p < 0 else R[:, p].transpose(0, 2, 1)@R[:, b]
                         for b, p in enumerate(rig.parents)], 1)
    local_error = float(np.abs(local(old['R'])[:, arm_bones]-local(new['R'])[:, arm_bones]).max())
    root = rig.bone_names.index('Root')
    head = rig.bone_names.index('Head')
    source = Path('/path/to/home/Documents/ChatGPT/salvage/assets/crew_tripo/crew_pear.glb')
    checks = {'source_asset_unchanged': sha256(source)==sha256(CHAR/'source.glb'),
        'source_asset_sha256': sha256(source),
        'arm_local_rotation_max_matrix_error': local_error,
        'root_rotation_max_matrix_error': float(np.abs(old['R'][:, root]-new['R'][:, root]).max()),
        'head_world_rotation_max_matrix_error': float(np.abs(old['R'][:, head]-new['R'][:, head]).max()),
        'forward_root_path_max_error': float(np.abs(old['t'][:, root, 1]-new['t'][:, root, 1]).max())}
    checks['passed'] = bool(checks['source_asset_unchanged'] and local_error<1e-6 and
        checks['root_rotation_max_matrix_error']<1e-6 and checks['head_world_rotation_max_matrix_error']<1e-6
        and checks['forward_root_path_max_error']<1e-6)
    report['preservation'] = checks
    report['limits'] = ['Leg regions include thigh attachments; paw checks cover smaller inferred regions.',
        'Peak strain refers to a local edge, not an entire limb.',
        'Torso clearance is a sampled convex proxy, not a triangle intersection certificate.']
    dump(OUT/'surface_comparison.json', report)
    if not checks['passed']:
        raise ValueError('Balance refit violated motion preservation contract')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
