"""Local, reproducible motion recovery from saved observations; no provider calls."""
from pathlib import Path
import json
import numpy as np
from .character_profile import load_profile, posture_report
from .stages.cleanup import motion_vertices
from .stages.ik import solve_ik_views
from .stages.refine import refine_and_cleanup


def recover_views(rig, views, frames, fps, directory, settings, front, profile=None, solve_kwargs=None, log=None, return_details=False):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    views = [{**v, 'frame_map': np.asarray(v.get('frame_map', np.arange(len(v['tracks']))))} for v in views]
    profile = load_profile(profile, rig)
    common = dict(solve_kwargs or {})
    if profile: common['motion_profile'] = profile
    action_report = None
    if settings.action_prior:
        from .reference_motion import CyclicExemplar, fit_timing, reference_weights
        from .stages.motion_quality import sha256
        if len(views) != 1 or len(views[0]['tracks']) != frames or not np.array_equal(views[0]['frame_map'], np.arange(frames)):
            raise ValueError('Action prior currently requires one contiguous steady-action view')
        exemplar = CyclicExemplar(settings.action_prior, rig)
        local, root, timing = fit_timing(rig, exemplar, views[0], fps)
        weights, counts = reference_weights(rig, views, frames)
        common.update(init=(local, root), pose_reference={'local': local, 'weights': weights})
        np.savez_compressed(directory/'action_reference.npz', local=local, root=root, weights=weights, observed_counts=counts)
        action_report = {'exemplar': str(settings.action_prior), 'sha256': sha256(settings.action_prior),
                         'timing': timing, 'reference': str(directory/'action_reference.npz'),
                         'inferred': 'Independent exemplar supplies full-body coordination, especially where source observations are missing.',
                         'policy': 'Prior weight .04 with >=20 influencing observed points; rises linearly to 2 with none. Experimental, not universal.'}
        (directory/'action_prior.json').write_text(json.dumps(action_report, indent=2)+'\n')
    first = solve_ik_views(rig, views, frames, fps, directory/'first_pass.bvh', iters=settings.ik_iters, log=log, **common)
    np.savez_compressed(directory/'first_pass.npz', R=first.R_world, t=first.t_root, fps=fps)
    result = refine_and_cleanup(rig, views, first, settings=settings, T=frames, fps=fps,
        out_bvh=directory/'refined.bvh', cleanup_bvh=directory/'cleanup.bvh',
        front=front, solve_kwargs=common, log=log)
    np.savez_compressed(directory/'refined.npz', R=result.refined.R_world, t=result.refined.t_root, fps=fps)
    R, t = result.R_world, result.t_all
    np.savez_compressed(directory/'motion.npz', R=R, t=t, fps=fps, bone_names=np.array(rig.bone_names))
    from . import bvh
    from .stages.fit import build_bvh
    bvh.write(build_bvh(rig, R, t, fps), directory/'motion.bvh')
    diagnostics = {'status': 'needs_review', 'stages': {}, 'objective_contract':
        'Motion fitting uses observations and declared priors. No skin-strain objective; unchanged skin is evaluated after fitting.',
        'cleanup': settings.cleanup, 'profile': profile, 'hidden_motion_prior': action_report or 'none; anatomical bounds do not reconstruct missing action'}
    for name, rot, trans in [('first_pass',first.R_world,first.t_root),('refined',result.refined.R_world,result.refined.t_root),('final',R,t)]:
        diagnostics['stages'][name] = posture_report(rig,rot,trans,profile,motion_vertices(rig,rot,trans)) if profile else {'status':'not_checked','reason':'No posture profile'}
    (directory/'motion_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    return (first, result, diagnostics) if return_details else (R, t, diagnostics)
