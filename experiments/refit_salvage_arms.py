"""Constrained, arm-only refit of saved tracks. No cloud calls or skin changes."""
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

from animagic import bvh, vcache
from animagic.arm_pose import shoulder_frame as basis, bend_frame
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.ik import IKModel, params_from_result
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, sha256
from experiments.salvage_run_pilot import CHAR, OUT as PILOT, dump

OUT = PILOT/'arm_refit_hinge'


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    rig = load_rig(CHAR/'rig/rig_data.npz')
    cdir = next((CHAR/'concepts').glob('*'))
    source = cdir/'fit/anim.bvh'
    motion = bvh.load(source)
    pos,rot = bvh.forward_kinematics(motion)
    order = [motion.index(n) for n in rig.bone_names]
    original_r,original_t = rot[:,order],pos[:,order]-rig.heads
    local,root = params_from_result(rig,original_r,original_t)
    original = motion_vertices(rig,original_r,original_t)
    T,fps = len(local),motion.fps
    cam = PinholeCamera.from_blender(json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high'])
    tracks = dict(np.load(cdir/'track/clip_00/tracks.npz'))
    chains = [[rig.bone_names.index(s+n) for n in ('_Upperarm','_ForearmRepair','_HandRepair')] for s in 'LR']
    descendants = []
    for chain in chains:
        own={chain[0]}
        for b,parent in enumerate(rig.parents):
            if parent in own: own.add(b)
        descendants.append(sorted(own))
    arms = sorted(set(sum(descendants,[])))
    arm_vertices = [np.flatnonzero(np.isin(rig.weights.argmax(1),group)) for group in descendants]
    track_cols = np.flatnonzero(np.isin(rig.weights[tracks['vert_idx']].argmax(1),arms))
    # All distal arm vertices participate in the clearance check, with a subset
    # used during fitting. Final clearance is reevaluated on the full surface.
    distal = [np.flatnonzero(np.isin(rig.weights.argmax(1),chain[1:])) for chain in chains]
    clearance_ids = np.unique(np.concatenate([a[::max(1,len(a)//180)] for a in distal]))
    ids = np.unique(np.r_[tracks['vert_idx'][track_cols],clearance_ids])
    lookup = {int(v):i for i,v in enumerate(ids)}
    tc = torch.tensor([lookup[int(i)] for i in tracks['vert_idx'][track_cols]])
    cc = torch.tensor([lookup[int(i)] for i in clearance_ids])
    model = IKModel(rig,cam,ids)
    fixed = torch.tensor(Rotation.from_rotvec(local.reshape(-1,3)).as_matrix().reshape(T,rig.n_bones,3,3))
    original_delta = torch.tensor(original_r)
    torso = rig.bone_names.index('Spine02')
    gait_targets=[]
    for side in 'LR':
        thigh,calf=[rig.bone_names.index(side+n) for n in ('_Thigh','_Calf')]
        direction=np.einsum('tij,j->ti',original_r[:,thigh],rig.heads[calf]-rig.heads[thigh])
        direction=np.einsum('tji,tj->ti',original_r[:,torso],direction)
        angle=np.unwrap(np.arctan2(direction[:,1],-direction[:,2]))
        gait_targets.append(np.clip(-1.3*(angle-np.mean(angle[round(fps):])),np.deg2rad(-45),np.deg2rad(45)))
    gait_target=torch.tensor(np.stack(gait_targets,axis=1))
    rt = torch.tensor(root)
    target = torch.tensor(tracks['tracks'][:,track_cols],dtype=torch.float64)
    valid = (tracks['visibility'][:,track_cols]>=.5) & tracks['observation_mask'][:,track_cols]
    valid[:round(fps)] = False
    visible = torch.tensor(valid,dtype=torch.float64)
    per_arm_cols = [torch.tensor(np.flatnonzero(np.isin(tracks['vert_idx'][track_cols],a))) for a in arm_vertices]
    # A conservative convex envelope of the fixed torso supplies missing depth.
    # It is a collision proxy, not an anatomical reconstruction from the video.
    body_bones = [rig.bone_names.index(n) for n in ['Hip','Waist','Spine01','Spine02']]
    body_ids = np.flatnonzero(np.isin(rig.weights.argmax(1),body_bones) & (rig.weights[:,arms].sum(1)<1e-6))
    hulls = [ConvexHull(v[body_ids]).equations for v in original]
    max_planes = max(map(len,hulls))
    planes = np.zeros((T,max_planes,4));planes[:,:,3]=-1000
    for i,h in enumerate(hulls): planes[i,:len(h)]=h
    hull = torch.tensor(planes)
    raw = torch.zeros((T,2,3),dtype=torch.float64,requires_grad=True)
    rest_frames = [(basis(torch.tensor(rig.heads[e]-rig.heads[u])),basis(torch.tensor(rig.heads[h]-rig.heads[e]))) for u,e,h in chains]
    def pose():
        abd = np.deg2rad(20)+np.deg2rad(22)*torch.sigmoid(raw[:,:,0])
        swing = gait_target+np.deg2rad(15)*torch.tanh(raw[:,:,1])
        bend = np.deg2rad(55)+np.deg2rad(60)*torch.sigmoid(raw[:,:,2])
        replacements = {b:torch.eye(3,dtype=torch.float64).expand(T,3,3) for b in arms}
        for j,(u,e,h) in enumerate(chains):
            sign=1 if j==0 else -1
            direction=torch.stack([sign*torch.sin(abd[:,j]),torch.cos(abd[:,j])*torch.sin(swing[:,j]),
                                   -torch.cos(abd[:,j])*torch.cos(swing[:,j])],-1)
            frame=basis(direction)
            upper=frame@rest_frames[j][0].T
            fore=bend_frame(frame,bend[:,j])@rest_frames[j][1].T
            # The recovered clavicle can already be rotated. Define anatomical
            # axes relative to the torso, then convert to the shoulder parent.
            parent=int(rig.parents[u])
            replacements[u]=original_delta[:,parent].transpose(1,2)@original_delta[:,torso]@upper
            replacements[e]=upper.transpose(1,2)@fore
        matrices=torch.stack([replacements.get(b,fixed[:,b]) for b in range(rig.n_bones)],1)
        D=[];P=[]
        for b,parent in enumerate(rig.parents):
            if parent<0: D.append(matrices[:,b]);P.append(model.heads[b]+rt)
            else:
                D.append(D[parent]@matrices[:,b])
                P.append(torch.einsum('tij,j->ti',D[parent],model.heads[b]-model.heads[parent])+P[parent])
        D,P=torch.stack(D,1),torch.stack(P,1)
        moved=torch.einsum('tnkij,nkj->tnki',D[:,model.bidx],model.rest[:,None,:]-model.heads[model.bidx])+P[:,model.bidx]
        vertices=(model.wk[None,:,:,None]*moved).sum(2)@model.A_rot.T+model.A_t
        c=vertices@model.R_wc.T+model.t_wc
        pixels=torch.stack([model.cx+model.f*c[:,:,0]/(-c[:,:,2]),model.cy-model.f*c[:,:,1]/(-c[:,:,2])],-1)
        return matrices,D,P,vertices,pixels,torch.stack([abd,swing,bend],-1)
    opt=torch.optim.Adam([raw],lr=.045)
    started=time.monotonic()
    for step in range(300):
        opt.zero_grad();matrices,D,P,v,px,angles=pose()
        error=torch.nn.functional.huber_loss(px[:,tc],target,reduction='none',delta=5).sum(-1)
        reprojection=sum((error[:,cols]*visible[:,cols]).sum()/visible[:,cols].sum().clamp_min(1) for cols in per_arm_cols)/2/580
        distance=(torch.einsum('tni,tpi->tnp',v[:,cc],hull[:,:,:3])+hull[:,None,:,3]).max(-1).values
        clearance=torch.relu(.003-distance[round(fps):])/rig.diag
        smooth=(angles[2:]-2*angles[1:-1]+angles[:-2]).square().mean()
        opposite=(angles[round(fps):,0,1]+angles[round(fps):,1,1]).square().mean()
        loss=reprojection+3000*clearance.square().mean()+50*clearance.square().max()+2*smooth+.012*opposite
        loss+=.004*(angles[:,:,0]-np.deg2rad(37.5)).square().mean()+.002*(angles[:,:,2]-np.deg2rad(90)).square().mean()
        loss.backward();opt.step()
        if step%100==0 or step==299:
            print(step,'loss',round(float(loss.detach()),5),'reprojection',round(float(reprojection.detach()),5),
                  'clearance deficit',round(float(clearance.max().detach()*rig.diag),5),flush=True)
    with torch.no_grad(): matrices,D,P,v,px,angles=pose()
    new_local=Rotation.from_matrix(matrices.numpy().reshape(-1,3,3))
    old_local=Rotation.from_rotvec(local.reshape(-1,3))
    ease=np.clip((np.arange(T)/fps-.25)/.75,0,1);ease=ease*ease*(3-2*ease)
    # Only the observed lead-in is blended; steady-state parameters remain constrained.
    corrected=(old_local*Rotation.from_rotvec((old_local.inv()*new_local).as_rotvec()*np.repeat(ease,rig.n_bones)[:,None])).as_rotvec().reshape(T,rig.n_bones,3)
    from animagic.stages.contact_cleanup import fk
    R,t=fk(rig,corrected,root)
    # Keep the source BVH's rounded translations exactly for unchanged bones.
    # Reconstruct only edited descendants from their unchanged shoulder parent.
    for b,parent in enumerate(rig.parents):
        if b not in arms:
            R[:,b],t[:,b]=original_r[:,b],original_t[:,b]
        else:
            L=Rotation.from_rotvec(corrected[:,b]).as_matrix()
            R[:,b]=R[:,parent]@L
            t[:,b]=(np.einsum('tij,j->ti',R[:,parent],rig.heads[b]-rig.heads[parent])+
                     rig.heads[parent]+t[:,parent]-rig.heads[b])
    verts=motion_vertices(rig,R,t)
    untouched=np.flatnonzero(rig.weights[:,arms].sum(1)<1e-8)
    delta=float(np.linalg.norm(verts[:,untouched]-original[:,untouched],axis=-1).max())
    if delta>1e-6: raise ValueError('Arm refit moved unaffected body/leg vertices')
    bvh.write(build_bvh(rig,R,t,fps),OUT/'run.bvh')
    np.savez_compressed(OUT/'solve.npz',R=R,t=t,angles=angles.numpy(),fps=fps)
    exported=export_skeletal(Settings(preview=False),CHAR/'rig/rigged.glb',OUT/'run.bvh',OUT,
        preview=False,bake_npz=OUT/'bake.npz',log_dir=OUT)
    quality=check_export(Settings(),CHAR/'rig/rig_data.npz',{'glb':exported['out']},OUT/'quality',
        frames=T,fps=fps,playback='loop',expected=OUT/'bake.npz',baseline=source)
    # Recheck all distal vertices against every torso hull on the actual export.
    actual=vcache.load(OUT/'quality/glb_reimport.npz')['verts']
    clearance_report=[]
    for j,a in enumerate(distal):
        depths=[]
        for frame in range(round(fps),T):
            h=hulls[frame];d=(actual[frame,a]@h[:,:3].T+h[:,3]).max(1);depths.append(float(np.maximum(-d,0).max()))
        clearance_report.append({'side':'LR'[j],'worst_convex_proxy_penetration':max(depths),'worst_frame':int(np.argmax(depths)+round(fps))})
    dump(OUT/'result.json',{'status':'needs_review','seconds':time.monotonic()-started,'source_bvh_sha256':sha256(source),
        'scope':'Arm-only constrained refit of saved tracks; torso/root/legs frozen. No new video, tracking, GPU, mesh or skin repair.',
        'arm_profile':{'chains':[[rig.bone_names[b] for b in c] for c in chains],
            'abduction_degrees':[20,42],'swing_prior':'Opposite same-side thigh swing relative to torso; remove mean and multiply by 1.3, capped at 45 degrees.',
            'swing_deviation_degrees':[-15,15],'elbow_flexion_degrees':[55,115]},
        'unaffected_vertices':len(untouched),'max_unaffected_vertex_change':delta,
        'clearance_proxy':clearance_report,'quality':quality['report'],'export':exported['out'],
        'limitations':['Torso convex envelope is a proxy; not continuous triangle intersection certification.',
                       'Original leg deformation and full-take loop failures are preserved, not repaired.']})
    print('Exported',exported['out'],clearance_report,flush=True)


if __name__=='__main__':main()
