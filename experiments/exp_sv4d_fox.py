"""Controlled SV4D fox benchmark: known motion, initial-frame correspondence, shared solve.

Only frame zero is used for generated-view calibration/correspondence. Ground-truth
motion after that frame is reserved for scoring. No production defaults change.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import bvh, vcache
from animagic.blender_runner import run_script
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.ground_truth import align_vertices
from animagic.rig import load_rig
from animagic.stages.cleanup import gait_phase, motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.ik import select_queries, solve_ik_views
from animagic.stages.refine import refine_and_cleanup
from animagic.stages.track import colour_filter
from experiments.local_tracker import LocalTracker

OUT = Path('experiments/out/sv4d_fox')
SRC = Path('runs/fox/validate/walk_side_high_tracking_shared')
FRAMES = np.arange(0, 41, 2)
FPS = 12
ANGLES = [0, 60, 120, 180, 240]


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def image0(video):
    cap = cv2.VideoCapture(str(video)); ok, frame = cap.read(); cap.release()
    if not ok:
        raise RuntimeError(f'Cannot read {video}')
    return frame


def blender_camera(cam, template):
    p = copy.deepcopy(template)
    M = np.eye(4); M[:3, :3] = cam.R_wc.T; M[:3, 3] = -cam.R_wc.T @ cam.t_wc
    p.update(matrix_world=M.tolist(), location=M[:3, 3].tolist(), resolution=[cam.width, cam.height],
             lens_mm=cam.f_px/cam.width*p['sensor_width_mm'], sensor_fit='HORIZONTAL',
             shift_x=(cam.width/2-cam.cx)/cam.width, shift_y=(cam.cy-cam.height/2)/cam.width)
    return p


def data():
    rig = load_rig('runs/fox/rig/rig_data.npz')
    gt = np.load(OUT/'truth.npz')
    cj = json.loads((OUT/'cameras.json').read_text())
    return rig, gt, cj


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    rig = load_rig('runs/fox/rig/rig_data.npz')
    source_rig = OUT/'source_rig.npz'
    if not source_rig.exists():
        run_script(Settings(), 'export_rig_data', input='runs/fox/source.glb', out=str(source_rig),
                   log_path=OUT/'source_rig.log')
    cache = vcache.load(SRC/'gt_verts.npz')
    verts, correspondence = align_vertices(rig, load_rig(source_rig), cache['verts'][FRAMES])
    gt = np.load(SRC/'gt_rotations.npz')
    assert json.loads(str(gt['bone_names'])) == rig.bone_names
    np.savez_compressed(OUT/'truth.npz', verts=verts, R=gt['R'][FRAMES], heads=gt['head_pos'][FRAMES], fps=FPS)
    vcache.save(OUT/'seed.npz', verts[:1], rig.faces, fps=FPS, up='z')
    cj = json.loads(Path('runs/fox/rig/turnaround/cameras.json').read_text())
    template = cj['cameras']['side_high']
    # Exact input transforms: crop/pad/resize, then upstream's 576-in-640 square preprocessing.
    raw = PinholeCamera.from_blender(template).cropped(.72, 240*.72, -40*.72, 576, 576)
    source = raw.cropped(.9, -28.8, -28.8, 576, 576)
    center = (rig.verts_world.min(0)+rig.verts_world.max(0))/2
    cameras = {f'v{a}': blender_camera(source.orbited(center, [0, 0, 1], np.radians(a)), template) for a in ANGLES}
    dump(OUT/'cameras.json', {'front': cj['front'], 'cameras': cameras})
    dump(OUT/'protocol.json', {
        'source_frames_zero_based': FRAMES.tolist(), 'fps': FPS, 'vertex_correspondence': correspondence,
        'initialization': 'Known native pose at frame zero only, for all query seeding and generated-view camera calibration.',
        'scoring': 'Frames 1 through 20 only; no later GT pose enters calibration or solver.',
        'variants': {'single': {}, 'true180': {'v180_weight': .5}, 'true180_matched': {'v180_weight': .5},
                     'generated180': {'v180_weight': .5}, 'generated4': {'each_generated_weight': .25},
                     'generated4_reversed': {'each_generated_weight': .25}},
        'cameras': 'Generated views: first-frame silhouette scale/translation followed by robust PnP; then frozen.',
        'correspondence': 'First-frame DIS flow: FB <2px, hue <11/180, <=32px transfer, 2px deduplication; PnP 4px threshold, final residual <6px; >=12 candidates and >=10 inliers.',
        'solver': '300 iterations, shared two-pass refinement and lock cleanup; identical policy across variants.',
        'production_default_changed': False})
    for a in ANGLES:
        folder = OUT/'truth_views'/f'v{a}'; folder.mkdir(parents=True, exist_ok=True)
        if not (folder/'gt.json').exists():
            r = run_script(Settings(), 'render_gt_animation', input='runs/fox/source.glb', action='Walk',
                           cameras=str(OUT/'cameras.json'), view=f'v{a}', out_dir=str(folder),
                           seconds=41/24, fps=24, texture='tracking', log_path=folder/'render.log')
            dump(folder/'gt.json', r)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(folder/'gt_video.mp4'),
                            '-vf', 'select=not(mod(n\\,2)),setpts=N/(12*TB)', '-r', '12',
                            '-frames:v', '21', '-c:v', 'libx264', '-crf', '16', str(folder/'clip.mp4')], check=True)
        if not (folder/'projection.npz').exists():
            run_script(Settings(), 'project_vertices', cache=str(OUT/'seed.npz'), cameras=str(OUT/'cameras.json'),
                       view=f'v{a}', out=str(folder/'projection.npz'), log_path=folder/'projection.log')
        print('Prepared true camera', a, flush=True)


def bbox(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    y, x = np.nonzero((hsv[..., 1] > 60) & (hsv[..., 2] > 40))
    return np.array([x.min(), y.min(), x.max(), y.max()], dtype=float)


def transfer_queries(reference, generated, cam, points, vertices, max_transfer=32):
    """Register one known initial pose to the generated first image; never sees later frames."""
    rb, gb = bbox(reference), bbox(generated)
    scale = float(np.sqrt(np.prod(gb[2:]-gb[:2])/np.prod(rb[2:]-rb[:2])))
    shift = (gb[:2]+gb[2:])/2-scale*(rb[:2]+rb[2:])/2
    A = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]], np.float32)
    aligned = cv2.warpAffine(reference, A, (576, 576), borderValue=(255, 255, 255))
    p = points*scale+shift
    gray0 = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(generated, cv2.COLOR_BGR2GRAY)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(gray0, gray1, None)
    back = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(gray1, gray0, None)
    xy = np.rint(p).astype(int).clip(0, 575)
    delta = flow[xy[:, 1], xy[:, 0]]
    q = p+delta
    qxy = np.rint(q).astype(int).clip(0, 575)
    fb = np.linalg.norm(delta+back[qxy[:, 1], qxy[:, 0]], axis=1)
    h0 = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)[xy[:, 1], xy[:, 0]].astype(float)
    h1 = cv2.cvtColor(generated, cv2.COLOR_BGR2HSV)[qxy[:, 1], qxy[:, 0]].astype(float)
    dh = np.abs(h0[:, 0]-h1[:, 0]); dh = np.minimum(dh, 180-dh)
    keep = (fb < 2) & (np.linalg.norm(delta, axis=1) < max_transfer) & (dh < 11) & (h0[:, 1] > 60) & (h1[:, 1] > 60)
    keep &= (q[:, 0] >= 2) & (q[:, 0] < 574) & (q[:, 1] >= 2) & (q[:, 1] < 574)
    _, unique = np.unique(np.floor(q/2).astype(int), axis=0, return_index=True)
    dedup = np.zeros(len(q), bool); dedup[unique] = True; keep &= dedup
    corrected = cam.cropped(scale, -shift[0], -shift[1], 576, 576)
    K = np.array([[corrected.f_px, 0, corrected.cx], [0, corrected.f_px, corrected.cy], [0, 0, 1]])
    cv_axes = np.diag([1., -1., -1.])
    rvec = cv2.Rodrigues(cv_axes@corrected.R_wc)[0]
    tvec = (cv_axes@corrected.t_wc).reshape(3, 1)
    if keep.sum() < 12:
        raise RuntimeError(f'Only {keep.sum()} credible initial matches; cannot calibrate this view')
    ok, rv, tv, inliers = cv2.solvePnPRansac(vertices[keep].astype(float), q[keep].astype(float), K, None,
        rvec=rvec, tvec=tvec, useExtrinsicGuess=True, iterationsCount=200,
        reprojectionError=4., confidence=.99, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inliers is None or len(inliers) < 10:
        raise RuntimeError('Initial-frame generated camera PnP failed')
    calibrated = PinholeCamera(cv_axes@cv2.Rodrigues(rv)[0], (cv_axes@tv).ravel(), corrected.f_px,
                              corrected.cx, corrected.cy, 576, 576)
    angle = float(np.degrees(Rotation.from_matrix(calibrated.R_wc@cam.R_wc.T).magnitude()))
    if angle > 30:
        raise RuntimeError(f'Generated camera differs by {angle:.1f} degrees from requested orientation')
    residual = np.linalg.norm(calibrated.project(vertices)-q, axis=1)
    keep &= residual < 6
    if keep.sum() < 10:
        raise RuntimeError('Fewer than ten matches fit the initial camera')
    report = {'initial_visible_queries': len(p), 'accepted_queries': int(keep.sum()), 'max_transfer_px': max_transfer, 'bbox_scale': scale,
              'bbox_shift': shift.tolist(), 'camera_rotation_change_deg': angle,
              'seed_median_reprojection_px': float(np.median(residual[keep])),
              'seed_median_transfer_px': float(np.median(np.linalg.norm(delta[keep], axis=1)))}
    return q[keep], keep, calibrated, report


def track(labels=None):
    rig, gt, cj = data()
    tracker = LocalTracker()
    colours = json.loads((SRC/'tracking_colours.json').read_text())
    reports = json.loads((OUT/'tracking_report.json').read_text()) if (OUT/'tracking_report.json').exists() else {}
    names = [('source', 0), ('true180', 180)] + [(f'generated{a}', a) for a in ANGLES[1:]]
    for label, a in names:
        if labels and label not in labels:
            continue
        folder = OUT/'track'/label; folder.mkdir(parents=True, exist_ok=True)
        if (folder/'view.json').exists():
            reports[label] = json.loads((folder/'view.json').read_text())['diagnostics']; continue
        cam = PinholeCamera.from_blender(cj['cameras'][f'v{a}'])
        projection = np.load(OUT/'truth_views'/f'v{a}'/'projection.npz')
        indices, points = select_queries(projection, max_points=1000, part_of_vertex=rig.weights.argmax(1),
                                          parents=rig.parents, margin_px=.012*np.ptp(cam.project(rig.verts_world)[:, 1]))
        if label == 'source':
            video = OUT/'outputs/000000_process_input.mp4'
        elif label == 'true180':
            video = OUT/'truth_views/v180/clip.mp4'
        else:
            video = OUT/'outputs'/f'000000_v{ANGLES.index(a):03d}.mp4'
        report = {'video': str(video), 'first_frame_pose_only': True}
        if label.startswith('generated'):
            points, keep, cam, match = transfer_queries(image0(OUT/'truth_views'/f'v{a}'/'clip.mp4'),
                                                        image0(video), cam, points, gt['verts'][0, indices])
            indices = indices[keep]; report.update(match)
        np.savez(folder/'queries.npz', pixels=points.astype(np.float32), vert_idx=indices)
        if not (folder/'raw/tracks.npz').exists():
            print('Tracking', label, len(indices), 'points', flush=True)
            tracker.track(video, folder/'queries.npz', folder/'raw', max_width=576)
        z = dict(np.load(folder/'raw/tracks.npz'))
        visibility, colour_stats = colour_filter(Settings(), video, z['tracks'], z['visibility'],
            [rig.bone_names[b] for b in rig.weights[indices].argmax(1)], colours)
        # Explicit background/wrong-part rejections must not regain weight through the occlusion floor.
        mask = ~((z['visibility'] >= .5) & (visibility < .5))
        np.savez_compressed(folder/'tracks.npz', tracks=z['tracks'], visibility=visibility,
                            observation_mask=mask, vert_idx=indices)
        counts = np.bincount(rig.weights[indices].argmax(1), minlength=rig.n_bones)
        report.update(points=len(indices), visible_fraction=float((visibility >= .5).mean()), colour_filter=colour_stats,
                      bone_query_counts={rig.bone_names[b]: int(n) for b, n in enumerate(counts) if n})
        for side in ['Left', 'Right']:
            bones = [i for i, n in enumerate(rig.bone_names) if side in n]
            m = np.isin(rig.weights[indices].argmax(1), bones)
            report[side.lower()+'_limb_visibility'] = float((visibility[:, m] >= .5).mean()) if m.any() else None
        dump(folder/'view.json', {'camera': cam.as_dict(), 'diagnostics': report})
        reports[label] = report
        print(label, report, flush=True)
    dump(OUT/'tracking_report.json', reports)


def load_view(label, weight=1):
    folder = OUT/'track'/label
    c = json.loads((folder/'view.json').read_text())['camera']
    cam = PinholeCamera(**{k: np.array(v) if k in ['R_wc', 't_wc'] else v for k, v in c.items()})
    z = dict(np.load(folder/'tracks.npz'))
    return dict(cams=cam, tracks=z['tracks'].astype(float), visibility=z['visibility'].astype(float),
                observation_mask=z['observation_mask'], vert_idx=z['vert_idx'], frame_map=np.arange(21),
                learn_camera=False, weight=weight)


def solve(labels=None):
    rig, gt, cj = data(); front = np.array(cj['front'])
    source = load_view('source')
    case_names = ['single', 'true180', 'true180_matched', 'generated180', 'generated4', 'generated4_reversed']
    gtverts = gt['verts'].astype(float)
    dom = rig.weights.argmax(1)
    far = np.array(['Right' in rig.bone_names[b] for b in dom])
    near = np.array(['Left' in rig.bone_names[b] for b in dom])
    eval_frames = np.arange(1, len(gtverts))
    def score(R, t):
        verts = motion_vertices(rig, R, t)
        error = np.linalg.norm(verts[eval_frames]-gtverts[eval_frames], axis=-1)/rig.diag
        rotation = Rotation.from_matrix((gt['R'][eval_frames].swapaxes(-1, -2)@R[eval_frames]).reshape(-1, 3, 3)).magnitude()
        pred = np.stack([source['cams'].project(v[source['vert_idx']]) for v in verts])
        m = (source['visibility'] >= .5) & source['observation_mask']; m[0] = False
        hind = np.isin(dom, [7, 8, 9, 10])
        fore = np.isin(dom, [18, 19, 20])
        return {'vertex_error_pct_diag': float(error.mean()*100), 'far_limb_error_pct_diag': float(error[:, far].mean()*100),
                'far_hind_error_pct_diag': float(error[:, hind].mean()*100),
                'far_front_error_pct_diag': float(error[:, fore].mean()*100),
                'near_limb_error_pct_diag': float(error[:, near].mean()*100),
                'rotation_error_deg': float(np.degrees(rotation).mean()),
                'source_visible_median_px': float(np.median(np.linalg.norm(pred-source['tracks'], axis=-1)[m])),
                'gait_phase': gait_phase(rig, verts, front),
                'per_frame_vertex_error_pct_diag': (error.mean(1)*100).tolist(),
                'per_bone_vertex_error_pct_diag': {rig.bone_names[b]: float(error[:, dom == b].mean()*100)
                                                 for b in range(rig.n_bones) if (dom == b).any()}}
    report = json.loads((OUT/'results.json').read_text()) if (OUT/'results.json').exists() else {
        'ground_truth_gait': gait_phase(rig, gtverts, front), 'cases': {}}
    for label in case_names:
        if labels and label not in labels:
            continue
        views = [source]
        if label in ['true180', 'true180_matched']:
            views += [load_view('true180', .5)]
            if label == 'true180_matched':
                wanted = load_view('generated180')['vert_idx']
                columns = np.array([list(views[-1]['vert_idx']).index(i) for i in wanted])
                for k in ['tracks', 'visibility', 'observation_mask']:
                    views[-1][k] = views[-1][k][:, columns]
                views[-1]['vert_idx'] = wanted
        elif label == 'generated180':
            views += [load_view('generated180', .5)]
        elif label.startswith('generated4'):
            extra = [load_view(f'generated{a}', .25) for a in ANGLES[1:]]
            if label.endswith('reversed'):
                for v in extra:
                    for k in ['tracks', 'visibility', 'observation_mask']:
                        v[k] = v[k][::-1].copy()
            views += extra
        views = copy.deepcopy(views)
        folder = OUT/'solve'/label; folder.mkdir(parents=True, exist_ok=True)
        if (folder/'result.json').exists():
            result = json.loads((folder/'result.json').read_text())
            motion = np.load(folder/'motion.npz')
            result['cleaned'].update(score(motion['R'], motion['t']))
            dump(folder/'result.json', result)
            report['cases'][label] = result
            continue
        settings = Settings(ik_iters=300, two_pass=True, cleanup='lock')
        first = solve_ik_views(rig, views, 21, FPS, folder/'pass1.bvh', iters=300)
        refined = refine_and_cleanup(rig, views, first, settings=settings, T=21, fps=FPS,
            out_bvh=folder/'pass2.bvh', cleanup_bvh=folder/'cleanup.bvh', front=front)
        clean = refined.cleaned
        t = clean['t_all']-clean['offset'][:, None, :]
        bvh.write(build_bvh(rig, clean['R_world'], t, FPS), folder/'inplace.bvh')
        np.savez_compressed(folder/'motion.npz', R=clean['R_world'], t=t)
        result = {'pass1': score(first.R_world, first.t_root), 'pass2': score(refined.refined.R_world, refined.refined.t_root),
                  'cleaned': score(clean['R_world'], t), 'cleanup': clean['stats']}
        dump(folder/'result.json', result); report['cases'][label] = result
        dump(OUT/'results.json', report)
        print(label, {stage: result[stage]['vertex_error_pct_diag'] for stage in ['pass1', 'pass2', 'cleaned']}, flush=True)
    dump(OUT/'results.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'track', 'solve'])
    p.add_argument('--labels', nargs='+')
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        globals()[args.stage](args.labels)
