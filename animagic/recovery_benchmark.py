"""Frozen exact-projection controls for numerical recovery and hidden-region error.

Truth supplies observations and scoring only; it never seeds or constrains a solve.
This isolates solver behavior, not video generation or tracking quality.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .camera import PinholeCamera
from .character_profile import descendants, load_profile
from .rig import load_rig
from .recovery import recover_views
from .stages.cleanup import motion_vertices
from .stages.motion_quality import sha256, evaluate_mesh


def withhold(tracks, mask, columns, first, stop):
    tracks, mask = tracks.copy(), mask.copy()
    mask[first:stop, columns] = False
    tracks[~mask] = 0  # Held-out coordinates are absent even if weighting regresses.
    return tracks, mask


def score(rig, truth_R, truth_t, R, t, affected):
    vertices = motion_vertices(rig,R,t); truth = motion_vertices(rig,truth_R,truth_t)
    error = np.linalg.norm(vertices-truth,axis=-1)/rig.diag*100
    joint = np.linalg.norm(t-truth_t,axis=-1)/rig.diag*100
    angle = np.degrees(Rotation.from_matrix((truth_R.swapaxes(-1,-2)@R).reshape(-1,3,3)).magnitude()).reshape(len(R),rig.n_bones)
    return {'whole_vertex_mean_pct_diag':float(error.mean()),
            'hidden_vertex_mean_pct_diag':float(error[:,affected].mean()),
            'unaffected_vertex_mean_pct_diag':float(error[:,~affected].mean()),
            'joint_position_mean_pct_diag':float(joint.mean()),
            'rotation_mean_deg':float(angle.mean())}


def benchmark(settings, rig_path, motion_path, cameras_path, out, *, hidden_region, profile=None, max_points=600, max_frames=48):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rig=load_rig(rig_path);profile=load_profile(profile,rig)
    z=np.load(motion_path); R,t=z['R'],z['t']; fps=float(z['fps'])
    if R.shape[1:] != (rig.n_bones,3,3) or t.shape != R.shape[:2]+(3,) or not np.isfinite(R).all() or not np.isfinite(t).all():
        raise ValueError('Invalid truth motion')
    if 'bone_names' not in z or list(z['bone_names']) != rig.bone_names:
        raise ValueError('Benchmark requires explicit matching bone names')
    frame_ids=np.arange(min(len(R),max_frames));R,t=R[frame_ids],t[frame_ids];T=len(R)
    if T<4 or fps<=0: raise ValueError('Benchmark requires at least four frames and positive FPS')
    cameras=json.loads(Path(cameras_path).read_text());cam=PinholeCamera.from_blender(cameras['cameras']['side_high'])
    vertices=motion_vertices(rig,R,t)
    ids=np.unique(np.linspace(0,len(rig.verts_world)-1,min(max_points,len(rig.verts_world)),dtype=int))
    # Entire limb influence is removed, including mixed seam vertices: no hidden truth leak.
    affected=rig.weights[:,descendants(rig,hidden_region)].sum(1)>1e-6
    if not affected.any() or affected.all(): raise ValueError('Hidden region must be a proper nonempty mesh subset')
    cols=affected[ids]
    if not cols.any() or cols.all(): raise ValueError('Insufficient sampled region coverage')
    xy=np.stack([cam.project(v[ids]) for v in vertices]);mask=np.ones(xy.shape[:2],bool)
    deps=[Path(rig_path),Path(motion_path),Path(cameras_path),Path(__file__),Path(__file__).with_name('recovery.py'),Path(__file__).with_name('character_profile.py'),Path(__file__).parent/'stages/ik.py',Path(__file__).parent/'stages/refine.py']
    protocol={'version':1,'mode':'exact_projection_solver_control','truth_qualification':'Numerical motion fixture; not an approved animation for this character. All-point control intentionally ignores occlusion.',
        'hidden_region':hidden_region,'frames':frame_ids.tolist(),'fps':fps,'query_ids':ids.tolist(),'iterations_per_pass':settings.ik_iters,
        'two_pass':settings.two_pass,'cleanup':settings.cleanup,'profile':profile,'truth_initialization':False,
        'input_hashes':{str(p.resolve()):sha256(p) for p in deps},'variants':['baseline','profile'] if profile else ['baseline']}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    results={}
    for variant in protocol['variants']:
        for case in ['observed','gap','absent']:
            first,stop=(T//3,2*T//3) if case=='gap' else (0,T) if case=='absent' else (0,0)
            tracks,accepted=withhold(xy,mask,cols,first,stop)
            path=out/variant/case;path.mkdir(parents=True)
            np.savez_compressed(path/'observations.npz',tracks=tracks,observation_mask=accepted,visibility=np.ones_like(accepted,float),vert_idx=ids,fps=fps)
            view={'cams':cam,'tracks':tracks,'visibility':np.ones_like(accepted,float),'observation_mask':accepted,'vert_idx':ids}
            print('benchmark',variant,case,flush=True)
            rot,trans,_=recover_views(rig,[view],T,fps,path,settings,np.array(cameras.get('front',[0,-1,0])),profile if variant=='profile' else None)
            metric=score(rig,R,t,rot,trans,affected)
            mesh=evaluate_mesh(rig,dict(verts=motion_vertices(rig,rot,trans),faces=rig.faces,fps=fps,up='z'))
            (path/'mesh_quality.json').write_text(json.dumps(mesh,indent=2)+'\n')
            metric['mesh_status']=mesh['status'];metric['motion_sha256']=sha256(path/'motion.npz')
            results[variant+'/'+case]=metric
            (out/'results.partial.json').write_text(json.dumps(results,indent=2)+'\n')
    for p,h in protocol['input_hashes'].items():
        if sha256(p)!=h: raise RuntimeError('Benchmark input changed during execution: '+p)
    report={'status':'measured_not_promoted','protocol':protocol,'results':results}
    if profile:
        report['profile_minus_baseline']={case:{k:results['profile/'+case][k]-results['baseline/'+case][k] for k in ['hidden_vertex_mean_pct_diag','unaffected_vertex_mean_pct_diag','joint_position_mean_pct_diag','rotation_mean_deg']} for case in ['observed','gap','absent']}
    if profile:
        deltas = report['profile_minus_baseline']
        regressed = any(d[k] > 1e-6 for d in deltas.values() for k in d)
        report['promotion'] = {'status': 'rejected_regression' if regressed else 'needs_independent_cases',
                               'rule': 'No target, unaffected, joint-position or rotation metric may regress; this fixture alone never promotes defaults.'}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report
