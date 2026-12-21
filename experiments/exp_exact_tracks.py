"""Oracle diagnostic: replace fox tracks with exact projections, retaining the rig/solver.

This deliberately consumes ground-truth motion to synthesize observations. It is
an upper-bound diagnostic, not a deployable animation method.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import bvh
from animagic.config import Settings
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.ik import IKModel, params_from_result, solve_ik_views
from animagic.stages.refine import refine_and_cleanup
from experiments.exp_sv4d_fox import data, dump, load_view, FPS

OUT = Path('experiments/out/exact_tracks')
CASES = {
    'single_masked': (['source'], False, {}),
    'two_masked': (['source', 'true180'], False, {}),
    'two_full': (['source', 'true180'], True, {}),
    'two_full_free_root': (['source', 'true180'], True, {'w_root': 0.0}),
    'two_full_1000': (['source', 'true180'], True, {'iterations': 1000}),
    'two_full_data_only': (['source', 'true180'], True,
        {'w_smooth': 0.0, 'w_prior': 0.0, 'w_twist': 0.0, 'w_floor': 0.0, 'w_depth': 0.0,
         'hinge_weight': 0.0}),
    'two_full_data_only_1000': (['source', 'true180'], True,
        {'w_smooth': 0.0, 'w_prior': 0.0, 'w_twist': 0.0, 'w_floor': 0.0, 'w_depth': 0.0,
         'hinge_weight': 0.0, 'iterations': 1000}),
    'two_masked_data_only_1000': (['source', 'true180'], False,
        {'w_smooth': 0.0, 'w_prior': 0.0, 'w_twist': 0.0, 'w_floor': 0.0, 'w_depth': 0.0,
         'hinge_weight': 0.0, 'iterations': 1000}),
}


def exact_views(gt, labels, full):
    views = [copy.deepcopy(load_view(label, 1.0 if label == 'source' else .5)) for label in labels]
    for v in views:
        v['tracks'] = np.stack([v['cams'].project(x[v['vert_idx']]) for x in gt['verts']])
        if full:
            # Idealized visibility, including coordinates of occluded points.
            # Keep query identities/count fixed: only dropout/confidence changes.
            v['visibility'] = np.ones(v['tracks'].shape[:2])
            v['observation_mask'] = np.ones(v['tracks'].shape[:2], dtype=bool)
    return views


def representability(rig, gt):
    model = IKModel(rig, load_view('source')['cams'], np.arange(len(rig.verts_arm)))
    local, root = params_from_result(rig, gt['R'], gt['heads']-rig.heads)
    with torch.no_grad():
        _, initial, _, _ = model(torch.tensor(local), torch.tensor(root))
        # The native clip animates Hip translation below two unweighted wrapper
        # bones. The solver can express the same mesh motion as root translation.
        delta = rig.world_to_arm(gt['verts']).mean(1)-rig.world_to_arm(initial.numpy()).mean(1)
        root += delta
        _, verts, _, _ = model(torch.tensor(local), torch.tensor(root))
    error = np.linalg.norm(verts.numpy()-gt['verts'], axis=-1)/rig.diag
    assert error.max() < 1e-5, 'The reference is not representable by the solver rig'
    dump(OUT/'representability.json', {
        'mean_vertex_error_pct_diag': float(error.mean()*100),
        'max_vertex_error_pct_diag': float(error.max()*100),
        'native_hip_translation_mapped_to_root': True,
        'note': 'GT pose parameters used only for this check, never to initialize a reconstruction.',
        'native_min_z': float(gt['verts'][..., 2].min()),
        'rest_floor_z': model.floor_z,
    })


def score(rig, gt, R, t, views):
    verts = motion_vertices(rig, R, t)
    error = np.linalg.norm(verts[1:]-gt['verts'][1:], axis=-1)/rig.diag*100
    dom = rig.weights.argmax(1)
    groups = {'far_limb': [i for i,n in enumerate(rig.bone_names) if 'Right' in n],
              'near_limb': [i for i,n in enumerate(rig.bone_names) if 'Left' in n],
              'far_hind': [7,8,9,10], 'far_front': [18,19,20],
              'paws': [5,6,9,10,15,20]}
    metrics = {'vertex_error_pct_diag': float(error.mean())}
    for label, bones in groups.items():
        metrics[label+'_error_pct_diag'] = float(error[:, np.isin(dom, bones)].mean())
    metrics['per_bone_vertex_error_pct_diag'] = {
        name: float(error[:, dom == b].mean()) for b,name in enumerate(rig.bone_names) if (dom == b).any()}
    # Foot centroids and vertical swing excursion emphasize visually important errors.
    metrics['feet'] = {}
    for b in [6,10,15,20]:
        pred, truth = verts[:, dom == b].mean(1), gt['verts'][:, dom == b].mean(1)
        metrics['feet'][rig.bone_names[b]] = {
            'centroid_error_pct_diag': float(np.linalg.norm(pred[1:]-truth[1:], axis=-1).mean()/rig.diag*100),
            'vertical_excursion_pct_diag': float(np.ptp(pred[1:,2])/rig.diag*100),
            'truth_vertical_excursion_pct_diag': float(np.ptp(truth[1:,2])/rig.diag*100)}
    metrics['views'] = []
    for v in views:
        pred = np.stack([v['cams'].project(x[v['vert_idx']]) for x in verts])
        err = np.linalg.norm(pred-v['tracks'], axis=-1)
        mask = (v['visibility'] >= .5) & v['observation_mask']; mask[0] = False
        metrics['views'].append({'exact_track_median_px': float(np.median(err[mask])),
                                 'exact_track_mean_px': float(err[mask].mean())})
    return metrics


def run(labels):
    OUT.mkdir(parents=True, exist_ok=True)
    rig, gt, cameras = data()
    representability(rig, gt)
    report = json.loads((OUT/'results.json').read_text()) if (OUT/'results.json').exists() else {}
    for label in labels:
        names, full, kwargs = CASES[label]
        kwargs = dict(kwargs)
        iters = kwargs.pop('iterations', 300)
        hinge_weight = kwargs.pop('hinge_weight', Settings().hinge_weight)
        folder = OUT/label; folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():
            report[label] = json.loads((folder/'result.json').read_text()); continue
        views = exact_views(gt, names, full)
        original_views = copy.deepcopy(views)
        start = time.monotonic()
        first = solve_ik_views(rig, views, len(gt['verts']), FPS, folder/'pass1.bvh', iters=iters, **kwargs)
        refined = refine_and_cleanup(rig, views, first, settings=Settings(ik_iters=iters, two_pass=True,
            cleanup='lock', hinge_weight=hinge_weight),
            T=len(gt['verts']), fps=FPS, out_bvh=folder/'pass2.bvh', cleanup_bvh=folder/'cleanup.bvh',
            front=np.array(cameras['front']), solve_kwargs=kwargs)
        clean = refined.cleaned
        stages = {'pass1': (first.R_world, first.t_root),
                  'pass2': (refined.refined.R_world, refined.refined.t_root),
                  'cleaned': (clean['R_world'], clean['t_all']-clean['offset'][:, None, :])}
        result = {'seconds': time.monotonic()-start,
                  'protocol': {'views': names, 'all_queries_visible': full, 'solve_kwargs': kwargs,
                               'counts': [len(v['vert_idx']) for v in views], 'iterations': iters,
                               'hinge_weight': hinge_weight,
                               'initialization': 'rest pose; no native motion initialization'},
                  'cleanup': clean['stats']}
        for stage, (R,t) in stages.items():
            result[stage] = score(rig, gt, R, t, original_views)
            np.savez_compressed(folder/f'{stage}.npz', R=R, t=t)
            if stage == 'cleaned':
                bvh.write(build_bvh(rig, R, t, FPS), folder/'cleaned_inplace.bvh')
        dump(folder/'result.json', result); report[label] = result
        dump(OUT/'results.json', report)
        print(label, {stage: round(result[stage]['vertex_error_pct_diag'], 5) for stage in stages},
              'seconds', round(result['seconds'], 1), flush=True)
    dump(OUT/'results.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--labels', nargs='+', choices=list(CASES),
        default=['single_masked', 'two_masked', 'two_full'])
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.labels)
