"""Frozen local missing-limb benchmark. Truth is loaded only after candidates exist."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.ground_truth import align_vertices
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import fk
from animagic.stages.fit import build_bvh
from animagic.stages.ik import params_from_result, solve_ik_views
from animagic.stages.motion_quality import evaluate_mesh, sha256
from animagic.stages.rig_quality import limb_groups
from animagic.stages.track import load_tracks
from experiments.periodic_limb_prior import complete_gap

OUT = Path('experiments/out/missing_limb')


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def main(cases):
    torch.set_num_threads(2)
    for case in cases:
        start = time.monotonic()
        char, action = ('pear', 'preset:biped:walk.001') if case == 'biped' else ('fox', case)
        src = Path(f'runs/{char}/validate/{action}_side_high_tracking_shared')
        dest = OUT/case; dest.mkdir(parents=True, exist_ok=True)
        if (dest/'result.json').exists():
            raise RuntimeError(f'{dest} already contains results; use a new output root for another trial')
        rig_path = Path(f'runs/{char}/rig/rig_data.npz'); rig = load_rig(rig_path)
        tracks_path = src/'track/tracks.npz'; saved = load_tracks(tracks_path)
        camera_path = Path(f'runs/{char}/rig/turnaround/cameras.json')
        camera = PinholeCamera.from_blender(json.loads(camera_path.read_text())['cameras']['side_high'])
        ids = saved['vert_idx']; T = len(saved['tracks']); fps = float(saved['fps'])
        groups = limb_groups(rig)
        # Freeze one hind-leg target by rest geometry, not reconstruction
        # or ground-truth score. Select the positive-X member of the hind pair.
        # The first two groups are explicitly recorded so inference is reviewable.
        target = max(groups[:2], key=lambda g: rig.heads[g['root'], 0])
        bones = target['bones']
        affected = rig.weights[:, bones].sum(1) > 1e-6
        hidden_cols = affected[ids]
        accepted = (saved['visibility'] >= .5) & saved.get('observation_mask', np.ones_like(saved['visibility'], bool))
        counts = accepted[:, hidden_cols].sum(1)
        donor_bones = [g['root'] for g in groups if g['root'] != target['root'] and
                       np.mean(np.any(accepted[:, np.isin(rig.weights[ids].argmax(1), g['bones'])], axis=1)) >= .75]
        input_paths = [rig_path, tracks_path, camera_path]
        protocol = {'case': case, 'target_bones': [rig.bone_names[b] for b in bones],
                    'hidden_track_columns': np.flatnonzero(hidden_cols).tolist(),
                    'donor_bones': [rig.bone_names[b] for b in donor_bones],
                    'frames': T, 'fps': fps, 'gap': [T//3, 2*T//3],
                    'iterations': 300, 'solver': 'unchanged single-pass solve_ik_views; no cleanup',
                    'mask_policy': 'original soft-visibility policy; only deliberate withholding is hard-masked',
                    'input_hashes': {str(p): sha256(p) for p in input_paths},
                    'prior_sha256': sha256(Path('experiments/periodic_limb_prior.py')),
                    'truth_used_for_candidate': False}
        dump(dest/'protocol.json', protocol)
        variants = {}
        priors = {}
        for label in ['observed', 'gap', 'absent']:
            missing = np.zeros(T, bool)
            if label == 'gap': missing[T//3:2*T//3] = True
            if label == 'absent': missing[:] = True
            mask = np.ones_like(saved['visibility'], bool)
            mask[np.ix_(missing, hidden_cols)] = False
            xy = saved['tracks'].astype(float).copy()
            # Remove held-out coordinates from the solver inputs, not merely their weight.
            xy[~mask] = 0
            data = {**saved, 'tracks': xy, 'observation_mask': mask, 'fps': fps}
            np.savez_compressed(dest/f'{label}_tracks.npz', **data)
            view = dict(cams=camera, vert_idx=ids, tracks=xy, visibility=saved['visibility'],
                        observation_mask=mask, frame_map=np.arange(T))
            print(case, label, 'solving', flush=True)
            solved = solve_ik_views(rig, [view], T, fps, dest/f'{label}.bvh', iters=300,
                                   log=lambda msg: print(case, label, msg, flush=True))
            R, t = solved.R_world, solved.t_root
            variants[label] = (R, t)
            np.savez_compressed(dest/f'{label}.npz', R=R, t=t, fps=fps)
            if label != 'observed':
                local, root = params_from_result(rig, R, t)
                completed, report = complete_gap(local, bones, donor_bones, counts*(~missing), missing, fps)
                priors[label] = report
                if report['applied']:
                    new_R, new_t = fk(rig, completed, root)
                    # Preserve all unaffected transforms exactly, not FK roundoff.
                    untouched = [b for b in range(rig.n_bones) if b not in bones]
                    new_R[:, untouched], new_t[:, untouched] = R[:, untouched], t[:, untouched]
                    new_R[~missing], new_t[~missing] = R[~missing], t[~missing]
                else: new_R, new_t = R.copy(), t.copy()
                variants[label+'_prior'] = (new_R, new_t)
                bvh.write(build_bvh(rig, new_R, new_t, fps), dest/f'{label}_prior.bvh')
                np.savez_compressed(dest/f'{label}_prior.npz', R=new_R, t=new_t, fps=fps)
                dump(dest/f'{label}_prior.json', report)
                print(case, label, 'prior', report, flush=True)
        # Evaluation begins here. Ground truth never enters either reconstruction.
        source_rig = src/'gt_rig_data.npz' if char == 'pear' else Path('experiments/out/sv4d_fox/source_rig.npz')
        gt_path = src/'gt_verts.npz'
        truth, correspondence = align_vertices(rig, load_rig(source_rig), vcache.load(gt_path)['verts'])
        gr = np.load(src/'gt_rotations.npz'); assert json.loads(str(gr['bone_names'])) == rig.bone_names
        diag = np.linalg.norm(np.ptp(rig.verts_world, axis=0)); results = {}
        for label, (R, t) in variants.items():
            vertices = motion_vertices(rig, R, t)
            vcache.save(dest/f'{label}_bake.npz', vertices, rig.faces, fps=fps, up='z')
            frames = np.arange(T//3, 2*T//3) if label.startswith('gap') else np.arange(1, T)
            error = np.linalg.norm(vertices[frames]-truth[frames], axis=-1)/diag*100
            joint_error = Rotation.from_matrix(np.einsum('tbij,tbjk->tbik', np.swapaxes(gr['R'][frames], -1, -2), R[frames]).reshape(-1, 3, 3)).magnitude().reshape(len(frames), rig.n_bones)*180/np.pi
            q = evaluate_mesh(rig, dict(verts=vertices, faces=rig.faces, fps=fps, up='z'), playback='loop')
            dump(dest/f'{label}_quality.json', q)
            results[label] = {'scored_frames': frames.tolist(),
                'target_vertex_mean_pct_diag': float(error[:, affected].mean()),
                'unaffected_vertex_mean_pct_diag': float(error[:, ~affected].mean()),
                'target_rotation_mean_degrees': float(joint_error[:, bones].mean()),
                'whole_vertex_mean_pct_diag': float(error.mean()),
                'quality_report': str(dest/f'{label}_quality.json'), 'quality_status': q['status']}
        for label in ['gap', 'absent']:
            base, prior = results[label], results[label+'_prior']
            results[label+'_prior']['target_error_change_pct'] = (prior['target_vertex_mean_pct_diag']/base['target_vertex_mean_pct_diag']-1)*100
        report = {'protocol': protocol, 'priors': priors, 'results': results,
                  'correspondence': correspondence, 'truth_hashes': {str(p):sha256(p) for p in [source_rig,gt_path,src/'gt_rotations.npz']},
                  'seconds': time.monotonic()-start, 'status': 'experimental_not_promoted'}
        dump(dest/'result.json', report)
        print(case, json.dumps(results), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('cases', nargs='+', choices=['walk','run','biped'])
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args(); OUT = args.out
    main(args.cases)
