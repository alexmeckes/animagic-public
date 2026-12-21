"""Replay frozen rig/video/tracks locally from neutral; preserve all historical runs."""
import json
from pathlib import Path
import numpy as np
from .camera import PinholeCamera
from .character_profile import load_profile
from .recovery import recover_views
from .rig import load_rig
from .stages.export import export_skeletal
from .stages.motion_quality import sha256, check_export
from .stages.observations import inspect_observations, observation_uncertainties
from .stages.rig_quality import qualify
from .stages.track import load_tracks
from .workflow import apply_workflow


def replay(settings, rig_path, rigged_path, tracks_path, cameras_path, out, *, source_video=None,
           view='side_high', profile=None, diagnostic=False, start=0, stop=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rig=load_rig(rig_path);profile_path=profile;profile=load_profile(profile,rig)
    paths=[Path(p) for p in [rig_path,rigged_path,tracks_path,cameras_path,source_video,profile_path,settings.action_prior] if p]
    hashes={str(p.resolve()):sha256(p) for p in paths}
    protocol={'version':1,'start_from':'neutral rest pose; no previous solved motion or repaired skin',
              'input_hashes':hashes,'diagnostic_override':diagnostic,'view':view,
              'frames_requested':[start,stop],'iterations_per_pass':settings.ik_iters,
              'two_pass':settings.two_pass,'cleanup':settings.cleanup,'hard_track_rejections':settings.hard_track_rejections,
              'profile':profile,'provider_calls':False}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    cameras=json.loads(Path(cameras_path).read_text());front=np.array(cameras.get('front',[0,-1,0]))
    qualification=qualify(settings,rig_path,rigged_path,out/'qualification',front=front,profile=profile)
    ref=inspect_observations(rig_path,tracks_path,out/'observations_full.json')
    data=load_tracks(tracks_path);fps=float(data['fps']);stop=len(data['tracks']) if stop is None else stop
    if start<0 or stop>len(data['tracks']) or stop-start<4: raise ValueError('Invalid replay frame interval')
    xy=data['tracks'][start:stop].astype(float);visibility=data['visibility'][start:stop]
    mask=data.get('observation_mask',np.ones_like(data['visibility'],bool))[start:stop].copy()
    # Keep the historical observation policy available as an explicit control.
    effective=mask if settings.hard_track_rejections else np.ones_like(mask)
    valid=np.isfinite(xy).all(-1)&np.isfinite(visibility)
    effective=effective&valid;xy=xy.copy();xy[~effective]=0
    np.savez_compressed(out/'observations.npz',tracks=xy,visibility=np.where(valid,visibility,0),
                        observation_mask=mask&valid,vert_idx=data['vert_idx'],fps=fps,
                        mask_provenance=str(data.get('mask_provenance','unknown')))
    interval=inspect_observations(rig_path,out/'observations.npz',out/'observations.json')
    report=json.loads((out/'observations.json').read_text())
    summary={'status':'needs_review','character':'saved-input-replay','candidate_export':{},'export':{},
             'quality':{'status':'not_checked'},'rig_qualification':{'status':qualification['status'],'report':qualification['report']},
             'observations':[interval],'uncertainties':observation_uncertainties([report],profile)}
    inputs=paths+[out/'protocol.json']
    if qualification['status']!='passed' and not diagnostic:
        summary['stopped_at']='rig_qualification';apply_workflow(summary,out,inputs)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary
    cam=PinholeCamera.from_blender(cameras['cameras'][view]);T=len(xy)
    views=[dict(cams=cam,tracks=xy,visibility=np.where(valid,visibility,0),observation_mask=effective,vert_idx=data['vert_idx'])]
    R,t,diagnostics=recover_views(rig,views,T,fps,out,settings,front,profile,log=lambda m: print(m,flush=True))
    export=export_skeletal(settings,Path(rigged_path),out/'motion.bvh',out/'export',preview=False,bake_npz=out/'export/bake.npz',log_dir=out/'logs')
    quality=check_export(settings,rig_path,{'glb':export['out']},out/'quality',frames=T,fps=fps,
                         playback=None,expected=out/'export/bake.npz',first_frame=1)
    summary.update(candidate_export={'glb':export['out'],'bvh':str(out/'motion.bvh')},export=quality['approved_export'],
                   quality={'status':quality['status'],'report':quality['report']},frames=T,fps=fps,
                   source_frames=[start,stop-1],motion_diagnostics=str(out/'motion_diagnostics.json'),
                   playback={'requested':'eventual_loop','validated':False,'reason':'Full source diagnostic; no forced closure'},
                   objective_contract=diagnostics['objective_contract'])
    apply_workflow(summary,out,inputs)
    for p,h in hashes.items():
        if sha256(p)!=h: raise RuntimeError('Input mutated during replay: '+p)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
