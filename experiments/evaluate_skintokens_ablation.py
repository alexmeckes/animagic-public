"""Qualify the four saved SkinTokens variants with no further generation."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.rig_quality import qualify, evaluate_rig, limb_groups
from animagic.stages.cleanup import motion_vertices
from experiments.exp_skintokens_ablation import OUT


def main():
    s = Settings()
    names = ['raw_native', 'raw_transfer', 'post_native', 'post_transfer']
    rigs = {}
    for name in names:
        folder = OUT/name; folder.mkdir(exist_ok=True)
        path = folder/'rig_data.npz'
        if not path.exists():
            run_script(s, 'export_rig_data', input=str(OUT/f'{name}.glb'), out=str(path), log_path=folder/'extract.log')
        rigs[name] = load_rig(path)
    src, dst = rigs['raw_native'], rigs['raw_transfer']
    if src.bone_names != dst.bone_names:
        raise RuntimeError('Native and transfer skeleton names differ; inspect before comparing')
    a, b = src.arm_to_world(src.heads), dst.arm_to_world(dst.heads)
    ac, bc = a-a.mean(0), b-b.mean(0)
    u, singular, vt = np.linalg.svd(ac.T@bc)
    rot = vt.T@u.T
    if np.linalg.det(rot) < 0:
        vt[-1] *= -1; rot = vt.T@u.T
    scale = np.sum((ac@rot.T)*bc)/np.sum(ac**2)
    error = np.linalg.norm(ac@rot.T*scale-bc, axis=1).max()
    original_front = np.asarray(json.loads(Path('runs/goat-fresh/rig/turnaround/cameras.json').read_text())['front'])
    native_front = rot.T@original_front
    result = {'skeleton_alignment': {'scale': float(scale), 'rotation': rot.tolist(),
              'max_joint_error_pct_diag': float(error/np.linalg.norm(np.ptp(dst.verts_world, axis=0))*100)}, 'variants': {}}
    if result['skeleton_alignment']['max_joint_error_pct_diag'] > .01:
        raise RuntimeError('Native/transfer skeletons do not match by similarity; cannot infer facing safely')
    for name in names:
        rig = rigs[name]
        front = original_front if name.endswith('transfer') else native_front
        q = qualify(s, OUT/name/'rig_data.npz', OUT/f'{name}.glb', OUT/name/'quality', front=front)
        result['variants'][name] = {'vertices': len(rig.verts_world), 'triangles': len(rig.faces), 'bones': rig.n_bones,
                                   'status': q['status'], 'failed_checks': q['failed_checks'],
                                   'limbs': q['limbs'], 'report': q['report'], 'pose_sheet': q['artifacts'].get('pose_sheet')}
        print(name, q['status'], [(g['root'], round(g['cross_limb_weights']['peak_pct'], 2),
              round(g['pose_deformation'].get('peak_pct', 0), 2)) for g in q['limbs']], flush=True)
    for kind in ['native', 'transfer']:
        a, b = rigs['raw_'+kind], rigs['post_'+kind]
        same = (a.bone_names == b.bone_names and a.verts_world.shape == b.verts_world.shape
                and np.array_equal(a.faces, b.faces) and np.allclose(a.verts_world, b.verts_world, atol=1e-6))
        result.setdefault('pair_correspondence', {})[kind] = {'same_topology_and_order': bool(same)}
        if same:
            result['pair_correspondence'][kind]['max_weight_change'] = float(np.abs(a.weights-b.weights).max())
            # Freeze the raw rig's regions and poses so improved weights cannot
            # improve the score merely by changing the inferred region boundary.
            front = original_front if kind == 'transfer' else native_front
            _, probe = evaluate_rig(a, front)
            groups = limb_groups(a)
            candidate_v = motion_vertices(b, probe['R'], probe['t'])
            edges = np.unique(np.sort(np.concatenate([a.faces[:, [0, 1]], a.faces[:, [1, 2]], a.faces[:, [2, 0]]]), axis=1), axis=0)
            fixed = []
            for i, group in enumerate(groups):
                others = [bone for j, g in enumerate(groups) if i != j for bone in g['bones']]
                selected = edges[np.isin(edges, group['distal']).all(1)]
                lengths = np.linalg.norm(a.verts_world[selected[:, 0]]-a.verts_world[selected[:, 1]], axis=1)
                selected, lengths = selected[lengths > a.diag*1e-6], lengths[lengths > a.diag*1e-6]
                metrics = {'root': a.bone_names[group['root']], 'vertices': len(group['distal'])}
                for label, rig, vertices in [('raw', a, probe['verts']), ('post', b, candidate_v)]:
                    strain = np.abs(np.linalg.norm(vertices[:, selected[:, 0]]-vertices[:, selected[:, 1]], axis=-1)/lengths-1)*100
                    metrics[label] = {'cross_limb_weight_peak_pct': float(rig.weights[np.ix_(group['distal'], others)].sum(1).max()*100),
                                      'edge_strain_peak_pct': float(strain.max()) if strain.size else None}
                fixed.append(metrics)
            result['pair_correspondence'][kind]['fixed_raw_regions_and_poses'] = fixed
    raw, post = np.load(OUT/'prediction_raw.npz'), np.load(OUT/'prediction_post.npz')
    result['prediction_control'] = {k: bool(np.array_equal(raw[k], post[k])) for k in ['vertices', 'faces', 'joints', 'parents']}
    _, inv, counts = np.unique(raw['vertices'], axis=0, return_inverse=True, return_counts=True)
    duplicate_groups = [np.flatnonzero(inv == i) for i in np.flatnonzero(counts > 1)]
    seams = {'coincident_position_groups': len(duplicate_groups), 'vertices_in_groups': sum(map(len, duplicate_groups))}
    for label, snapshot in [('raw', raw), ('post', post)]:
        span = np.array([np.ptp(snapshot['skin'][ids], axis=0).max() for ids in duplicate_groups])
        seams[label] = {'groups_with_weight_disagreement_over_1pct': int((span > .01).sum()),
                        'max_weight_disagreement': float(span.max())}
    result['coincident_weights'] = seams
    native, transferred = rigs['raw_native'], rigs['raw_transfer']
    nh, th = native.arm_to_world(native.heads), transferred.arm_to_world(transferred.heads)
    aligned = (native.verts_world-nh.mean(0))@rot.T*scale+th.mean(0)
    distance, matched = cKDTree(aligned).query(transferred.verts_world)
    result['raw_transfer_weight_audit'] = {
        'max_position_match_distance': float(distance.max()),
        'max_weight_difference': float(np.abs(native.weights[matched]-transferred.weights).max()),
        'method': 'Nearest positions after skeleton-derived similarity alignment; bone names match.'}
    (OUT/'evaluation.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
