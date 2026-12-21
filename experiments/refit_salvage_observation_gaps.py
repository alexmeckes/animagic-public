"""Apply the same-take gap prior to Salvage's saved generated run, locally."""
from pathlib import Path
import json
import numpy as np

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import fk
from animagic.stages.fit import build_bvh
from animagic.stages.ik import params_from_result
from animagic.stages.observations import evaluate_observations
from animagic.stages.track import load_tracks
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, sha256
from experiments.periodic_limb_prior import complete_gap

OUT = Path('experiments/out/salvage_run_pilot/observation_gaps')
BASE = Path('experiments/out/salvage_run_pilot')
CHAR = Path('runs/salvage-pear')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = BASE/'balance_refit_guarded/solve.npz'
    skin = BASE/'skin_refined'
    rig = load_rig(skin/'rig_data.npz')
    query_rig = load_rig(CHAR/'rig/rig_data.npz')
    assert rig.bone_names == query_rig.bone_names
    np.testing.assert_allclose(rig.verts_world, query_rig.verts_world, atol=1e-6)
    np.testing.assert_allclose(rig.heads, query_rig.heads, atol=1e-6)
    track = next((CHAR/'concepts').glob('*/track/clip_00/tracks.npz'))
    tracks = load_tracks(track)
    evidence = evaluate_observations(query_rig, tracks)
    counts = np.array(next(b for b in evidence['bones'] if b['name'] == 'R_Thigh')['subtree']['accepted_points_per_frame'])
    bones = {rig.bone_names.index('R_Thigh')}
    for b, p in enumerate(rig.parents):
        if p in bones: bones.add(b)
    bones = sorted(bones)
    saved = np.load(source); old_R, old_t = saved['R'], saved['t']
    local, root = params_from_result(rig, old_R, old_t)
    first = 24; fps = 24
    missing = counts[first:] < 3
    completed, prior = complete_gap(local[first:], bones, [rig.bone_names.index('L_Thigh')],
                                   counts[first:], missing, fps)
    if not prior['applied']:
        raise RuntimeError(prior['reason'])
    new_local = local.copy(); new_local[first:] = completed
    R, t = fk(rig, new_local, root)
    changed_frames = np.r_[np.zeros(first, bool), missing]
    unchanged_bones = [b for b in range(rig.n_bones) if b not in bones]
    R[:, unchanged_bones], t[:, unchanged_bones] = old_R[:, unchanged_bones], old_t[:, unchanged_bones]
    R[~changed_frames], t[~changed_frames] = old_R[~changed_frames], old_t[~changed_frames]
    cameras = CHAR/'rig/turnaround/cameras.json'
    cam = PinholeCamera.from_blender(json.loads(cameras.read_text())['cameras']['side_high'])
    accepted = (tracks['visibility'] >= .5) & tracks['observation_mask']
    ids = tracks['vert_idx']
    results = {}; surfaces = {}
    for label, rr, tt in [('before', old_R, old_t), ('candidate', R, t)]:
        dest = OUT/label; dest.mkdir(exist_ok=True)
        vertices = motion_vertices(rig, rr, tt); surfaces[label] = vertices
        bvh.write(build_bvh(rig, rr, tt, fps), dest/'run.bvh')
        np.savez_compressed(dest/'solve.npz', R=rr, t=tt, fps=fps)
        vcache.save(dest/'motion.npz', vertices, rig.faces, fps=fps, up='z')
        px = np.array([cam.project(v[ids]) for v in vertices])
        errors = np.linalg.norm(px-tracks['tracks'], axis=-1)
        trusted = accepted & (np.arange(len(rr))[:, None] >= first)
        target = rig.weights[ids][:, bones].sum(1) > 1e-6
        results[label] = {'trusted_reprojection_median_px':float(np.median(errors[trusted])),
            'target_trusted_reprojection_median_px':float(np.median(errors[trusted & target[None]]))}
        print(label, 'exporting', flush=True)
        export_skeletal(Settings(), skin/'rigged.glb', dest/'run.bvh', dest, preview=False,
                        bake_npz=dest/'bake.npz', log_dir=dest)
        q = check_export(Settings(), skin/'rig_data.npz', {'glb':str(dest/'animated.glb')}, dest/'quality',
                         frames=len(rr), fps=fps, playback='loop', expected=dest/'bake.npz')
        results[label]['quality_status'] = q['status']
        results[label]['quality_report'] = str(q['report'])
    unaffected = rig.weights[:, bones].sum(1) <= 1e-6
    delta = np.linalg.norm(surfaces['candidate']-surfaces['before'], axis=-1)
    report = {'status':'needs_review', 'prior':prior, 'first_source_frame':first,
        'changed_source_frames':np.flatnonzero(changed_frames).tolist(),
        'max_unaffected_vertex_change':float(delta[:,unaffected].max()),
        'max_change_outside_gaps':float(delta[~changed_frames].max()),
        'max_vertex_change_model_units':float(delta.max()), 'results':results,
        'input_hashes':{str(p):sha256(p) for p in [source,track,skin/'rigged.glb',skin/'rig_data.npz']},
        'scope':'Natural right-leg observation gaps in saved generated Salvage motion. Static repaired skin held fixed. No authored-run motion used.',
        'limitations':['No reference truth for generated motion; lower reprojection error is not motion correctness.',
                       'Existing guided arm and balance repairs remain in the input.',
                       'Never-observed right arm is unchanged.',
                       'Full eight-second take is not a closed-loop delivery.',
                       'Existing mesh deformation and contact problems remain subject to actual-export review.']}
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__': main()
