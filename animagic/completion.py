"""Reusable, opt-in completion of saved periodic motion; no provider or solver rerun."""
import json
from pathlib import Path
import numpy as np
from .cyclic_completion import complete
from .rig import load_rig
from .stages.motion_quality import sha256
from .stages.fit import build_bvh
from . import bvh


def complete_saved(rig_path, motion_path, observations_path, profile_path, out):
    """All inputs use the same frame interval; profile declares the inferred cadence."""
    rig=load_rig(rig_path)
    profile=json.loads(Path(profile_path).read_text())
    if profile.get('coordinates')!='X-left Z-up' or profile.get('action')!='alternating_cyclic':
        raise ValueError('Completion requires explicit X-left Z-up and alternating_cyclic declarations')
    if not str(profile.get('period_source','')).strip():
        raise ValueError('Declare period_source; a fitted cadence is inferred evidence')
    with np.load(motion_path) as z:
        if list(z['bone_names'])!=rig.bone_names:raise ValueError('Motion bone correspondence differs')
        R,t,fps=z['R'],z['t'],float(z['fps'])
    with np.load(observations_path) as z:
        # Require a saved effective mask, never silently reinterpret historical tracking.
        view={k:z[k] for k in ('tracks','visibility','observation_mask','vert_idx')}
        observation_fps=float(z['fps'])
    if len(view['tracks'])!=len(R) or not np.isfinite(fps) or fps<=0 or not np.isfinite(observation_fps) or abs(observation_fps-fps)>1e-6:
        raise ValueError('Motion and observations must have identical frame intervals and fps')
    paths=[rig_path,motion_path,observations_path,profile_path,Path(__file__),Path(__file__).with_name('cyclic_completion.py'),Path(__file__).with_name('reference_motion.py')]
    hashes={str(Path(p).resolve()):sha256(p) for p in paths}
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    protocol={'input_hashes':hashes,'profile':profile,'provider_calls':False,
              'scope':'Diagnostic motion candidate. Motion, deformation, loop and engine acceptance require fresh review.'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    R1,t1,report=complete(rig,R,t,[view],profile['period_frames'],profile['pairs'])
    np.savez_compressed(out/'motion.npz',R=R1,t=t1,fps=fps,bone_names=np.array(rig.bone_names))
    bvh.write(build_bvh(rig,R1,t1,fps),out/'motion.bvh')
    report['input_hashes']=hashes
    report['artifacts']={str(p.resolve()):sha256(p) for p in [out/'motion.npz',out/'motion.bvh']}
    (out/'completion.json').write_text(json.dumps(report,indent=2)+'\n')
    for p,h in hashes.items():
        if sha256(p)!=h:raise RuntimeError('Completion input mutated: '+p)
    return report
