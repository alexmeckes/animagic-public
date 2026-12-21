"""Local cached regression: one contact policy, no generation/tracking or GT fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import cleanup_contacts, paw_groups
from animagic.stages.fit import build_bvh
from animagic.stages.playback import settled_end

OUT = Path('experiments/out/contact_cleanup')


def dump(path, obj):
    def convert(x):
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(obj, indent=2, default=convert, allow_nan=False)+'\n')


def read_motion(rig, path):
    z = bvh.load(path); P, R = bvh.forward_kinematics(z)
    ids = [z.index(n) for n in rig.bone_names]
    assert None not in ids
    return SimpleNamespace(R_world=R[:, ids], t_root=P[:, ids]-rig.heads), z.fps


def metrics(rig, R, t, fps, views):
    v = motion_vertices(rig, R, t)
    groups = paw_groups(rig)
    ids = np.concatenate([g['vert_idx'] for g in groups])
    scale = float(np.linalg.norm(np.ptp(rig.verts_world, axis=0)))
    floor = float(rig.verts_world[:, 2].min())
    low = np.stack([v[:, g['vert_idx'], 2].min(1) for g in groups], 1)
    root = rig.arm_to_world(rig.heads[0]+t[:, 0])
    n = min(len(root), round(fps)+1)
    result = dict(min_clearance_pct_diag=float((low.min()-floor)/scale*100),
        full_mesh_min_clearance_pct_diag=float((v[..., 2].min()-floor)/scale*100),
        full_mesh_settled_end=settled_end(v, fps, scale),
        paws_settled_end=settled_end(v[:, ids], fps, scale),
        airborne_frames=np.flatnonzero(np.all(low-floor > .025*scale, axis=1)).tolist(),
        root_final_speed_pct_diag_s=float(np.linalg.norm(np.diff(root[-n:], axis=0), axis=-1).mean()*fps/scale*100))
    result['paws_final_half_second'] = settled_end(v[:, ids], fps, scale, hold_seconds=.5)
    view = views[0]; cam = view['cams']
    pred = np.stack([cam.project(x[view['vert_idx']]) for x in v])
    mask = view['visibility'] >= .5
    err = np.linalg.norm(pred-view['tracks'], axis=-1)
    result['visible_track_median_px'] = float(np.median(err[mask]))
    return result, v


def run(label):
    folder = OUT/label; folder.mkdir(parents=True, exist_ok=True)
    if label in ['jump', 'walk_stop']:
        char = 'raccoon-fresh'
        prefix = 'the-raccoon-lowers' if label == 'jump' else 'the-raccoon-walks'
        src = next(Path(f'runs/{char}/concepts').glob(prefix+'*'))
        before_path, old_path = src/'ik/all_clips.bvh', src/'fit/anim.bvh'
        track_path = src/'track/clip_00/tracks.npz'
        truth = None
    elif label == 'exact_walk':
        char = 'fox'; src = Path('experiments/out/exact_tracks/two_full_data_only_1000')
        before_path, old_path = src/'pass2.bvh', src/'cleaned_inplace.bvh'
        from experiments.exp_sv4d_fox import data, load_view
        from experiments.exp_exact_tracks import exact_views
        rig, gt, cj = data(); views = exact_views(gt, ['source', 'true180'], True)
        truth = gt['verts']
    else:
        char, action = ('pear', 'preset:biped:walk.001') if label == 'biped' else ('fox', label)
        src = Path(f'runs/{char}/validate/{action}_side_high_tracking_shared')
        before_path, old_path = src/'ik_tracked.bvh', src/'ik_cleanup.bvh'
        track_path = src/'track/tracks.npz'
        from animagic.ground_truth import align_vertices
        rig = load_rig(f'runs/{char}/rig/rig_data.npz')
        source_rig = src/'gt_rig_data.npz' if char == 'pear' else Path('experiments/out/sv4d_fox/source_rig.npz')
        truth, _ = align_vertices(rig, load_rig(source_rig), vcache.load(src/'gt_verts.npz')['verts'])
    if label != 'exact_walk':
        rig = load_rig(f'runs/{char}/rig/rig_data.npz')
        cj = json.loads(Path(f'runs/{char}/rig/turnaround/cameras.json').read_text())
        cam = PinholeCamera.from_blender(cj['cameras']['side_high'])
        z = np.load(track_path)
        views = [dict(cams=cam, tracks=z['tracks'].astype(float), visibility=z['visibility'].astype(float), vert_idx=z['vert_idx'])]
    res, fps = read_motion(rig, before_path); T = len(res.R_world)
    assert len(views[0]['tracks']) == T
    old, _ = read_motion(rig, old_path)
    report = dict(source=src, rig=char, fps=fps, frames=T, ground_truth=truth is not None,
                  infer_travel=truth is None, baseline=before_path, old=old_path)
    inputs = [before_path, old_path, Path(f'runs/{char}/rig/rig_data.npz')]
    if label != 'exact_walk': inputs.append(track_path)
    report['input_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    report['policy_sha256'] = hashlib.sha256(Path('animagic/stages/contact_cleanup.py').read_bytes()).hexdigest()
    start = time.monotonic()
    result = cleanup_contacts(rig, res, views=views, T=T, fps=fps, out_bvh=folder/'contact_inplace.bvh',
        front=cj.get('front', [0, -1, 0]), infer_travel=truth is None, log=lambda s: print(label, s, flush=True))
    report['seconds'] = time.monotonic()-start
    report['contact'] = result['stats']
    bvh.write(build_bvh(rig, result['R_world'], result['t_all'], fps), folder/'animation.bvh')
    np.savez_compressed(folder/'motion.npz', R=result['R_world'], t=result['t_all'], offset=result['offset'])
    for key, R, t in [('before', res.R_world, res.t_root), ('old_cleanup', old.R_world, old.t_root),
                      ('contact', result['R_world'], result['t_all']-result['offset'][:, None])]:
        met, v = metrics(rig, R, t, fps, views)
        if truth is not None:
            met['gt_vertex_error_pct_diag'] = float(np.linalg.norm(v[1:]-truth[1:], axis=-1).mean()/rig.diag*100)
        if key == 'contact':
            met['policy'] = report['contact']
            world_offset = result['offset'] @ rig.arm_world[:3, :3].T
            vcache.save(folder/'bake.npz', v+world_offset[:, None], rig.faces, fps=fps, up='z')
        report[key] = met
    final, _ = metrics(rig, result['R_world'], result['t_all'], fps, views)
    # Travel intentionally departs from the fixed-camera tracks; score projection before adding it.
    final.pop('visible_track_median_px')
    report['final'] = final
    dump(folder/'results.json', report)
    print(label, json.dumps({k: report[k] for k in ['seconds', 'before', 'old_cleanup', 'final']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--cases', nargs='+', default=['jump', 'walk_stop', 'walk', 'run', 'biped', 'exact_walk'])
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args(); OUT = args.out; torch.set_num_threads(2)
    for label in args.cases: run(label)
