"""Independent kinematic diagnostics for the motion-only review artifacts."""
import argparse
import json
from pathlib import Path
import numpy as np
from animagic import bvh
from animagic.rig import load_rig
from animagic.stages.fit import build_bvh
from animagic.camera import PinholeCamera
from animagic.stages.track import load_tracks


def main(out):
    rig=load_rig('runs/salvage-pear/rig/rig_data.npz');idx={n:i for i,n in enumerate(rig.bone_names)}
    weights=np.zeros_like(rig.weights)
    for i,name in enumerate(rig.bone_names):
        target=name
        for part in ['Thigh','Calf','Upperarm']:
            if part+'Twist' in name:target=name[:2]+part
        if 'ToeBase' in name:target=name[:2]+'Foot'
        if 'NeckTwist' in name:target='Head'
        weights[:,idx[target]]+=rig.weights[:,i]
    owner=weights.argmax(1);motion=np.load(out/'motion.npz');R=motion['R'];P=motion['t']+rig.heads
    controls=np.load(out/'controls.npz');report={'feet':{}}
    low=[]
    for side in 'LR':
        bone=idx[side+'_Foot'];ids=np.flatnonzero(owner==bone)
        vertices=rig.arm_to_world(np.einsum('tij,vj->tvi',R[:,bone],rig.verts_arm[ids]-rig.heads[bone])+P[:,bone,None])
        lowest=vertices[:,:,2].min(1);low.append(lowest)
        report['feet'][side]={'minimum_z':float(lowest.min()),'maximum_lowest_z':float(lowest.max()),
                              'near_floor_frames':int((lowest<=.005).sum()),'frames':len(lowest)}
    report['both_feet_above_5mm_frames']=int((np.minimum(*low)>.005).sum())
    body=R[:,idx['Spine02']];up=body[:,:,2];forward=-body[:,:,1]
    right=np.c_[-forward[:,1],forward[:,0],np.zeros(len(forward))];right/=np.linalg.norm(right,axis=1,keepdims=True)
    lateral=np.degrees(np.arcsin(np.clip(np.sum(up*right,axis=1),-1,1)))
    report['upper_chest_local_heading_lateral_tilt_deg']={'median':float(np.median(lateral)),
        'max_abs':float(abs(lateral).max()),
        'scope':'Spine02 axis in its own horizontal heading; not whole-body posture. Use whole_body_posture.json for core bones and surface axes in a common pelvis frame.'}
    report['arm_abduction_deg']=np.degrees(np.max(controls['arm_angles'][:,:,0],axis=0)).tolist()
    central=(motion['source_frames']>=114)&(motion['source_frames']<142)
    report['central_cycle_knee_peak_deg']=np.degrees(controls['knee_angles'][central].max(0)).tolist()
    changes=[]
    for side in 'LR':
        for a,b in [('Thigh','Calf'),('Calf','Foot'),('Upperarm','ForearmRepair'),('ForearmRepair','HandRepair')]:
            i,j=idx[side+'_'+a],idx[side+'_'+b];rest=np.linalg.norm(rig.heads[j]-rig.heads[i])
            actual=np.linalg.norm(P[:,j]-P[:,i],axis=1);changes.append(np.abs(actual/rest-1).max())
    report['max_segment_length_change_pct']=float(max(changes)*100)
    report['rest_upper_arm_lengths']={s:float(np.linalg.norm(rig.heads[idx[s+'_ForearmRepair']]-rig.heads[idx[s+'_Upperarm']])) for s in 'LR'}
    assert np.isfinite(R).all() and np.isfinite(P).all()
    assert report['max_segment_length_change_pct']<1e-6
    bvh.write(build_bvh(rig,R,motion['t'],float(motion['fps'])),out/'motion.bvh')
    # Verify serialized joint trajectories, not just the optimizer's arrays.
    serialized=bvh.load(out/'motion.bvh');p2,r2=bvh.forward_kinematics(serialized)
    order=[serialized.index(n) for n in rig.bone_names]
    report['bvh_roundtrip_joint_max_error']=float(np.linalg.norm(p2[:,order]-P,axis=-1).max())
    assert report['bvh_roundtrip_joint_max_error']<1e-5
    report['scope']='Rigid segment and posture diagnostics; no self-collision, contact-slip, loop-closure or skinned-mesh qualification.'
    tracks=load_tracks(next(Path('runs/salvage-pear/concepts').glob('*/track/clip_00/tracks.npz')))
    queries=tracks['vert_idx'];frames=motion['source_frames'];confidence=weights.max(1)
    valid=(tracks['visibility'][frames]>=.5)&tracks['observation_mask'][frames]&(confidence[queries]>=.65)[None]
    camera=PinholeCamera.from_blender(json.loads(Path('runs/salvage-pear/rig/turnaround/cameras.json').read_text())['cameras']['side_high'])
    def errors(rotations,pivots):
        bones=owner[queries]
        vertices=rig.arm_to_world(np.einsum('tnij,nj->tni',rotations[:,bones],rig.verts_arm[queries]-rig.heads[bones])+pivots[:,bones])
        pixels=np.stack([camera.project(v) for v in vertices])
        return np.linalg.norm(pixels-tracks['tracks'][frames],axis=-1)
    current_error=errors(R,P)
    old=np.load(Path('experiments/out/salvage_run_pilot/conditioned_run_final/solve_24.npz'));cycle=(frames-114)%28
    before_error=errors(old['R'][cycle],old['t'][cycle]+rig.heads)
    heldout=queries%5==0;report['segment_reprojection_px']={};report['observation_inventory']={}
    for side in 'LR':
        for part in ['Thigh','Calf','Foot','Upperarm','ForearmRepair','HandRepair']:
            name=side+'_'+part;cols=owner[queries]==idx[name];mask=valid&cols[None]&heldout[None]
            report['segment_reprojection_px'][name]={
                'heldout':float(np.median(current_error[mask])) if mask.any() else None,
                'rejected_motion_heldout':float(np.median(before_error[mask])) if mask.any() else None}
            report['observation_inventory'][name]={'accepted':int((valid&cols[None]).sum()),'heldout':int(mask.sum())}
    (out/'kinematics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
