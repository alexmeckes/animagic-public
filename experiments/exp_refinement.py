"""Ablate second-pass weights, hinge constraints, and initialization on cached truth.

No cloud calls. Saves independent candidates, cleanup, and scores under experiments/out/refinement.
"""
from pathlib import Path
import argparse
import copy
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.cleanup import cleanup_motion, gait_phase, motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.ik import hinge_axes_from_motion, params_from_result, pass2_inputs, solve_ik_views
from animagic.validate import _score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actions', nargs='+', default=['walk', 'run'])
    parser.add_argument('--variants', nargs='+', default=['pass1', 'repeat', 'weights', 'hinge', 'both', 'continue', 'both_warm'])
    parser.add_argument('--out', type=Path, default=Path('experiments/out/refinement'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rig = load_rig('runs/fox/rig/rig_data.npz')
    cj = json.loads(Path('runs/fox/rig/turnaround/cameras.json').read_text())
    cams = {k: PinholeCamera.from_blender(v) for k, v in cj['cameras'].items()}
    cam, front = cams['side_high'], np.asarray(cj['front'])
    results = {'iterations': 300, 'cleanup_iterations': 120, 'cases': {}}
    for action in args.actions:
        src = Path(f'runs/fox/validate/{action}_side_high_tracking_v2')
        z = dict(np.load(src/'track/tracks.npz'))
        cache = vcache.load(src/'gt_verts.npz')
        gtv = vcache.to_zup(cache['verts'], cache['up']).astype(float)
        truth = np.load(src/'gt_rotations.npz')
        assert json.loads(str(truth['bone_names'])) == rig.bone_names
        T, fps = len(gtv), float(cache['fps'])
        view = dict(cams=cam, tracks=z['tracks'].astype(float), visibility=z['visibility'].copy(),
                    vert_idx=z['vert_idx'], frame_map=np.arange(T), learn_camera=False)
        dest = args.out/action
        dest.mkdir(exist_ok=True)
        base = solve_ik_views(rig, [view], T, fps, dest/'pass1.bvh', iters=300)
        axes = hinge_axes_from_motion(base.R_world, rig.parents)

        def score(R, t):
            s = _score(rig, R, t, truth['R'], gtv, rig.weights.sum(0)>1e-6)
            verts = motion_vertices(rig, R, t)
            s['phase'] = gait_phase(rig, verts, front)
            s['heldout'] = {}
            for name in ['front', 'three_quarter']:
                c = cams[name]
                scale = np.ptp(c.project(rig.verts_world)[:, 1])
                e = np.concatenate([np.linalg.norm(c.project(verts[f])-c.project(gtv[f]), axis=1) for f in range(0,T,4)])
                s['heldout'][name] = float(e.mean()/scale)
            e = np.stack([np.linalg.norm(cam.project(verts[f][z['vert_idx']])-view['tracks'][f],axis=1) for f in range(T)])
            s['source_visible_median_px'] = float(np.median(e[view['visibility']>=0.5]))
            return s

        case = {'truth_phase': gait_phase(rig,gtv,front), 'variants': {}}
        for name in args.variants:
            views = [copy.deepcopy(view)]
            kw = {}
            if name in ['weights','both','both_warm']:
                pass2_inputs(rig, views, base, weights='global')
            if name in ['hinge','both','both_warm']:
                kw.update(hinge_axes=axes, w_hinge=2.0)
            if name in ['continue','both_warm']:
                kw['init'] = params_from_result(rig,base.R_world,base.t_root)
            res = base if name=='pass1' else solve_ik_views(rig,views,T,fps,dest/f'{name}.bvh',iters=300,**kw)
            before = score(res.R_world,res.t_root)
            # Match validate.py's baseline: cleanup learns axes from the latest result.
            # pipeline.py instead retains the first-pass axes (tested separately on the generated clip).
            cleanup_kw = dict(hinge_axes=hinge_axes_from_motion(res.R_world,rig.parents),w_hinge=2.0) if name in ['hinge','both','both_warm'] else {}
            cl = cleanup_motion(rig,res,views=views,T=T,fps=fps,out_bvh=dest/f'{name}_lock.bvh',
                                front=front,solve_kwargs=cleanup_kw)
            inplace = cl['t_all']-cl['offset'][:,None,:]
            after = score(cl['R_world'],inplace)
            bvh.write(build_bvh(rig,cl['R_world'],inplace,fps),dest/f'{name}_cleaned_inplace.bvh')
            bvh.write(build_bvh(rig,cl['R_world'],cl['t_all'],fps),dest/f'{name}_cleaned_world.bvh')
            np.savez_compressed(dest/f'{name}.npz',R=res.R_world,t=res.t_root,clean_R=cl['R_world'],clean_t=inplace,offset=cl['offset'])
            case['variants'][name]={'before':before,'after':after,'cleanup':cl['stats']}
            print(f"{action} {name}: {100*before['vertex_err']:.3f}% -> clean {100*after['vertex_err']:.3f}%, rot {after['rot_err_deg_mean']:.2f}, front {100*after['heldout']['front']:.2f}%, slide {cl['stats'].get('slide_after_lock',float('nan')):.3f}",flush=True)
            results['cases'][action]=case
            (args.out/'results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
