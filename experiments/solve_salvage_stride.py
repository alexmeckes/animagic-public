"""Whole-stride tracking/contact solve on Salvage's fixed repaired rig and skin."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
import torch

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.ik import IKModel, params_from_result
from animagic.stages.contact_cleanup import fk
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, sha256
from animagic.stages.track import load_tracks
from experiments.repair_salvage_skin import strain_report

BASE=Path('experiments/out/salvage_run_pilot')
SKIN=BASE/'skin_refined'; SOURCE=BASE/'final_repair_smooth'
OUT=BASE/'whole_stride'


def design(phase, harmonics=3):
    a=2*np.pi*np.asarray(phase)
    return np.stack([np.ones(len(a))]+[f(k*a) for k in range(1,harmonics+1) for f in [np.sin,np.cos]],axis=1)


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def main(warm_start=None, iterations=360, support_guard=False):
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    rig=load_rig(SKIN/'rig_data.npz'); names=rig.bone_names
    source=np.load(SOURCE/'solve.npz'); aa,root=params_from_result(rig,source['R'],source['t'])
    duration=len(aa)/float(source['fps']);N=56;fps=N/duration
    base_phase=np.arange(len(aa)+1)/len(aa)
    aa_spline=CubicSpline(base_phase,np.r_[aa,aa[:1]],axis=0,bc_type='periodic')
    root_spline=CubicSpline(base_phase,np.r_[root,root[:1]],axis=0,bc_type='periodic')
    phase=np.arange(N)/N;fixed=torch.tensor(aa_spline(phase));rt0=torch.tensor(root_spline(phase))
    camera_path=Path('runs/salvage-pear/rig/turnaround/cameras.json')
    cam=PinholeCamera.from_blender(json.loads(camera_path.read_text())['cameras']['side_high'])
    model=IKModel(rig,cam,np.arange(len(rig.verts_world)))
    legs=[[names.index(side+'_'+part) for part in ['Thigh','Calf','Foot']] for side in 'LR']
    floor=float(rig.verts_world[:,2].min());diag=float(np.linalg.norm(np.ptp(rig.verts_world,axis=0)))
    soles=[np.flatnonzero((rig.weights[:,leg[2]]>.7)&(rig.verts_world[:,2]<floor+.008*diag)) for leg in legs]
    if min(map(len,soles))<8:raise ValueError('Insufficient boot sole support')
    with torch.no_grad(): _,old,D,P=model(fixed,rt0)
    period_metadata=json.loads((BASE/'final_repair/result.json').read_text())
    belt=float(period_metadata['inferred_belt_speed_model_units_per_second'])
    centers=[26,13];weights=[];targets=[];support=[]
    for j,ids in enumerate(soles):
        distance=(phase*28-centers[j]+14)%28-14
        u=np.clip((np.abs(distance)-3)/3,0,1);weight=1-u*u*(3-2*u)
        core=np.abs(distance)<=3
        c=old[:,ids].mean(1).numpy()
        target=c.copy();target[:,0]=np.median(c[core,0]);target[:,1]=np.mean(c[core,1])+belt*distance/24
        target[:,2]=floor+np.mean(rig.verts_world[ids,2]-floor)
        weights.append(torch.tensor(weight));targets.append(torch.tensor(target));support.append(torch.tensor(core))
    # Explicit Salvage control profile. X is the flexion axis in the inspected
    # rest skeleton. Other calf axes are fixed; helpers have zero skin weight.
    bounds=np.deg2rad([60,20,20, 45, 60,15,20])
    initial=[]
    for hip,knee,foot in legs:
        values=np.c_[fixed[:,hip].numpy(), fixed[:,knee,0].numpy(), fixed[:,foot].numpy()]
        normalized=values/bounds
        normalized[:,3]=(np.maximum(values[:,3],np.deg2rad(3))-np.deg2rad(45))/np.deg2rad(45)
        initial.append(np.arctanh(np.clip(normalized,-.93,.93)))
    basis=torch.tensor(design(phase))
    coeff=torch.tensor(np.linalg.lstsq(basis.numpy(),np.stack(initial,1).reshape(N,-1),rcond=None)[0],requires_grad=True)
    height=torch.zeros((basis.shape[1],2),dtype=torch.float64,requires_grad=True)
    if warm_start is not None:
        warm=np.load(warm_start)
        with torch.no_grad():
            coeff.copy_(torch.tensor(warm['coeff']));height.copy_(torch.tensor(warm['height']))
    limits=torch.tensor(bounds)
    track_path=next(Path('runs/salvage-pear/concepts').glob('*/track/clip_00/tracks.npz'))
    data=load_tracks(track_path);frames=np.arange(114,142);queries=data['vert_idx']
    target_px=torch.tensor(data['tracks'][frames],dtype=torch.float64)
    trust=torch.tensor(((data['visibility'][frames]>=.5)&data['observation_mask'][frames]).astype(float))
    leg_columns=[]
    for chain in legs:
        subtree={chain[0]}
        for b,p in enumerate(rig.parents):
            if p in subtree:subtree.add(b)
        leg_columns.append(torch.tensor(np.flatnonzero(np.isin(rig.weights[queries].argmax(1),list(subtree)))))
    edges=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0)
    leg_vertices=rig.weights[:,np.array(legs).ravel()].sum(1)>.1
    edges=edges[leg_vertices[edges].any(1)]
    length=np.linalg.norm(rig.verts_world[edges[:,0]]-rig.verts_world[edges[:,1]],axis=1)
    keep=length>diag*1e-6;edges=torch.tensor(edges[keep]);length=torch.tensor(length[keep])
    old_strain=torch.abs(torch.linalg.vector_norm(old[:,edges[:,0]]-old[:,edges[:,1]],dim=-1)/length-1)
    def pose(bas=basis, fixed_pose=fixed, base_root=rt0):
        angles=torch.tanh(bas@coeff).reshape(len(bas),2,7)*limits
        local=fixed_pose.clone()
        for j,(hip,knee,foot) in enumerate(legs):
            local[:,hip]=angles[:,j,:3]
            local[:,knee]=torch.stack([angles[:,j,3]+np.deg2rad(45),angles[:,j,3]*0,angles[:,j,3]*0],dim=1)
            local[:,foot]=angles[:,j,4:]
        adjustment=torch.tanh(bas@height)*torch.tensor([.015,.055])
        rt=base_root+torch.stack([adjustment[:,0],adjustment[:,0]*0,adjustment[:,1]],dim=1)
        px,v,D,P=model(local,rt)
        return local,rt,px,v,D,P
    opt=torch.optim.Adam([coeff,height],lr=.025)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,iterations,eta_min=.0008)
    history=[]
    for step in range(iterations):
        opt.zero_grad();local,rt,px,v,D,P=pose()
        error=torch.nn.functional.huber_loss(px[::2,queries],target_px,reduction='none',delta=4).sum(-1)
        track_loss=sum((error[:,cols]*trust[:,cols]).sum()/trust[:,cols].sum().clamp_min(1) for cols in leg_columns)/2/500
        strain=torch.abs(torch.linalg.vector_norm(v[:,edges[:,0]]-v[:,edges[:,1]],dim=-1)/length-1)
        loss=track_loss+30*((v-old)/diag).square().mean()
        loss+=10*torch.relu(strain-.25).square().topk(min(100,len(length)),dim=1).values.mean()
        loss+=10*torch.relu(strain-old_strain-.03).square().topk(min(100,len(length)),dim=1).values.mean()
        if support_guard:
            # Preserve each edge's existing full-cycle envelope without fixing
            # which phase reaches that envelope. Explicit worst-edge protection
            # complements the earlier average of the worst hundred edges.
            loss+=1000*torch.relu(strain-old_strain.max(0).values[None]).square().max()
        penetration=torch.relu(floor+.00035*diag-v[:,:,2].min(1).values)/diag
        loss+=40000*penetration.square().mean()
        for j,(ids,weight,target,core) in enumerate(zip(soles,weights,targets,support)):
            foot=v[:,ids];center=foot.mean(1)
            loss+=4000*(((center-target)/diag).square().sum(1)*weight).mean()
            relative=torch.tensor(rig.verts_world[ids]-rig.verts_world[ids].mean(0))
            loss+=2500*((foot-center[:,None]-relative)/diag).square().mean((1,2)).mul(weight).mean()
            if support_guard:
                spread=(foot[:,:,2].max(1).values-foot[:,:,2].min(1).values)/diag
                loss+=50000*(torch.relu(spread-.008).square()*weight).mean()
            vel=(torch.roll(center,-1,0)-center)*fps
            both=core&torch.roll(core,-1,0)
            loss+=250*(((vel[both,:2]-torch.tensor([0.,belt]))/diag).square().sum(1)).mean()
            loss+=300*((center[:,0]-target[:,0])/diag).square().mean()
        acceleration=(torch.roll(v,-1,0)-2*v+torch.roll(v,1,0))*fps**2/diag
        acceleration_norm=torch.linalg.vector_norm(acceleration,dim=-1)
        loss+=.2*torch.relu(acceleration_norm-18).square().mean()+.2*torch.relu(acceleration_norm.max()-20).square()
        loss+=.01*(acceleration.square().sum(-1)).mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite stride loss')
        loss.backward();opt.step();scheduler.step()
        if step%90==0 or step==iterations-1:
            item={'step':step,'loss':float(loss.detach()),'track_loss':float(track_loss.detach()),'floor_pct_diag':float(penetration.max().detach()*100),'acceleration_pct_diag_s2':float(acceleration_norm.max().detach()*100)}
            history.append(item);print(item,flush=True)
    # Evaluate the same continuous controls at 72 and 144 FPS. No separate
    # per-frame patch or post-solve height envelope is introduced.
    np.savez_compressed(OUT/'controls.npz',coeff=coeff.detach().numpy(),height=height.detach().numpy(),bounds=bounds)
    results={}
    for rate in [72,144]:
        n=round(duration*rate);ph=np.arange(n)/n
        with torch.no_grad(): local,rt,px,v,D,P=pose(torch.tensor(design(ph)),torch.tensor(aa_spline(ph)),torch.tensor(root_spline(ph)))
        R=D.numpy();t=P.numpy()-rig.heads[None]
        np.savez_compressed(OUT/f'solve_{rate}.npz',R=R,t=t,fps=rate)
        vcache.save(OUT/f'motion_{rate}.npz',v.numpy(),rig.faces,fps=rate,up='z')
        results[str(rate)]={'strain':strain_report(load_rig('runs/salvage-pear/rig/rig_data.npz'),v.numpy()),
            'knee_flexion_degrees':{side:[float(np.degrees(local[:,legs[j][1],0].numpy()).min()),float(np.degrees(local[:,legs[j][1],0].numpy()).max())] for j,side in enumerate('LR')}}
        if rate==72:
            bvh.write(build_bvh(rig,np.r_[R,R[:1]],np.r_[t,t[:1]],rate),OUT/'run.bvh')
            export_skeletal(Settings(),SKIN/'rigged.glb',OUT/'run.bvh',OUT,preview=False,loop=True,bake_npz=OUT/'bake.npz',log_dir=OUT)
    q=check_export(Settings(),SKIN/'rig_data.npz',{'glb':str(OUT/'animated.glb')},OUT/'quality',frames=85,fps=72,playback='loop',expected=OUT/'bake.npz',first_frame=0)
    dump(OUT/'result.json',{'status':q['status'],'quality':str(q['report']),'source_frames':[114,142],'duration_seconds':duration,
        'belt_speed':belt,'stance_centers_source_phase':centers,'history':history,'results':results,'support_guard':support_guard,
        'input_hashes':{str(p):sha256(p) for p in [SKIN/'rigged.glb',SKIN/'rig_data.npz',SOURCE/'solve.npz',track_path]},
        'profile':'Salvage-specific hip/ankle controls and forward X-axis knee hinge, 0–90 degrees; three temporal harmonics.',
        'scope':'Whole-stride solve with trusted source observations, fixed stance timing and belt speed, knee control, floor and deformation terms. Fixed rig and repaired skin. No manually authored-run motion.',
        'limitations':['Stance timing and belt speed remain inferred from the prior stride.', 'No reference truth exists for the generated video.','Torso/arm rotations are preserved; root height/lateral position may adjust.','This is not a universal anatomical profile or a production default.']})
    print(OUT/'result.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--warm-start',type=Path);parser.add_argument('--iterations',type=int,default=360)
    parser.add_argument('--support-guard',action='store_true');args=parser.parse_args();OUT=args.out
    main(args.warm_start,args.iterations,args.support_guard)
