"""Direct, declared skeletal retargeting; source video and 2D fitting are absent."""
from pathlib import Path
import json
import numpy as np
from .rig import load_rig
from .reference_motion import retarget, CyclicExemplar
from .stages.contact_cleanup import fk
from .stages.fit import build_bvh
from .stages.motion_quality import sha256
from . import bvh


def retarget_run(rig_path, source_path, mapping_path, out, *, fps=60., cycles=2):
    rig=load_rig(rig_path);mapping=json.loads(Path(mapping_path).read_text())
    with np.load(source_path) as z:source={k:z[k] for k in z.files}
    if not np.isfinite(fps) or fps<=0 or not isinstance(cycles,int) or cycles<1:raise ValueError('Invalid output timing')
    if not np.allclose(rig.arm_world,np.eye(4),atol=1e-6):raise ValueError('Direct retarget requires identity target armature')
    if any(n not in rig.bone_names for n in mapping['bones']):raise ValueError('Missing target mapping bone')
    if any(n not in list(source['names']) for n in mapping['bones'].values()):raise ValueError('Missing source mapping bone')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    paths=[rig_path,source_path,mapping_path,Path(__file__),Path(__file__).with_name('reference_motion.py')]
    protocol={'method':'Direct source bone directions and body rotations; target bone lengths. No recovery solver.',
              'input_hashes':{str(Path(p).resolve()):sha256(p) for p in paths},'mapping':mapping,'fps':fps,'cycles':cycles,
              'assumptions':['Declared anatomical correspondence and aligned heading.','Source motion is periodic. Only a constant floor registration; target contacts/clearance are not solved.']}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    local,root,report=retarget(rig,source,mapping['bones'],mapping['segments'],mapping['left_hips'])
    period_seconds=float(source['period_frames']/source['fps']);period_frames=round(period_seconds*fps)
    np.savez_compressed(out/'exemplar.npz',local=local,root=root,period_frames=source['period_frames'],bone_names=np.array(rig.bone_names))
    frames=period_frames*cycles+1;local,root=CyclicExemplar(out/'exemplar.npz',rig).sample(frames,period_frames,0)
    R,t=fk(rig,local,root);ix={n:i for i,n in enumerate(rig.bone_names)};lows=[]
    # Freeze the geometric sole envelope; do not let different weights choose different ground registration.
    for side,sign in [('L',1),('R',-1)]:
        foot=ix[side+'_Foot'];ids=(sign*rig.verts_arm[:,0]>0)&(rig.verts_arm[:,2]<=mapping['sole_max_z'])
        if ids.sum()<10:raise ValueError('Insufficient geometric sole coverage')
        v=np.einsum('tij,vj->tvi',R[:,foot],rig.verts_arm[ids]-rig.heads[foot])+t[:,foot,None]+rig.heads[foot]
        lows.append(v[:,:,2].min(1))
    lift=-float(np.min(lows));root[:,2]+=lift;R,t=fk(rig,local,root)
    np.savez_compressed(out/'motion.npz',R=R,t=t,fps=fps,bone_names=np.array(rig.bone_names))
    bvh.write(build_bvh(rig,R,t,fps),out/'motion.bvh')
    report.update(period_seconds=period_seconds,output_period_seconds=period_frames/fps,frames=frames,fps=fps,
                  constant_floor_registration=lift,closure_max_R=float(np.max(abs(R[-1]-R[0]))),closure_max_t=float(np.max(abs(t[-1]-t[0]))),
                  status='diagnostic_needs_review',root_registration='Mean source origin removed; one fixed geometric sole registration, never frame-by-frame clamping.')
    (out/'retarget.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
