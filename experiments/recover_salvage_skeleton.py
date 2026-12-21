"""Motion-only diagnostic: fit rigid segment observations, never condition skin.

The missing right arm is explicitly inferred from a shifted left-arm prior.
This is not a claim of recovered ground-truth motion or an approved animation.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from animagic import bvh
from animagic.arm_pose import shoulder_frame, bend_frame
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.ik import IKModel, params_from_result, axis_angle_to_matrix
from animagic.stages.track import load_tracks
from animagic.stages.motion_quality import sha256
from experiments.running_motion_prior import infer_schedule
from experiments.salvage_body_posture import CORE, centroid_moments, observables, posture_loss

BASE=Path('experiments/out/salvage_run_pilot')
OUT=BASE/'skeleton_recovery'
START,END=84,168


def main(steps=320,anatomical=False,posture=False,initial=None,running=False,material_contact=False,whole_body=False,fixed_schedule=None):
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    rig_path=Path('runs/salvage-pear/rig/rig_data.npz');rig=load_rig(rig_path)
    names=rig.bone_names;idx={n:i for i,n in enumerate(names)}
    if whole_body:
        skin_path=BASE/'conditioned_run_final/rig_data.npz';skin=load_rig(skin_path)
        assert skin.bone_names==names and np.max(abs(skin.heads-rig.heads))<1e-6
        offsets,masses=map(torch.tensor,centroid_moments(skin))
        core_ids=[idx[n] for n in CORE]
    concept=next(Path('runs/salvage-pear/concepts').glob('*'))
    track_path=concept/'track/clip_00/tracks.npz';data=load_tracks(track_path)
    fps=24;T=END-START;frames=np.arange(START,END)
    camera=PinholeCamera.from_blender(json.loads(Path('runs/salvage-pear/rig/turnaround/cameras.json').read_text())['cameras']['side_high'])
    # Collapse helper weights to primary rigid segments, preserving point IDs.
    primary=[]
    for bone,name in enumerate(names):
        target=name
        for part in ['Thigh','Calf','Upperarm']:
            if part+'Twist' in name:target=name[:2]+part
        if 'ToeBase' in name:target=name[:2]+'Foot'
        if 'NeckTwist' in name:target='Head'
        primary.append(idx[target])
    weights=np.zeros_like(rig.weights)
    for b,p in enumerate(primary):weights[:,p]+=rig.weights[:,b]
    owner=weights.argmax(1);confidence=weights.max(1)
    proxy=copy.deepcopy(rig);proxy.weights=np.eye(rig.n_bones)[owner]
    queries=data['vert_idx'];strong=confidence[queries]>=.65
    valid=(data['visibility'][START:END]>=.5)&data['observation_mask'][START:END]&strong[None]
    # Only points observed somewhere participate; unseen bones still exist.
    columns=np.flatnonzero(valid.any(0));queries=queries[columns];valid=valid[:,columns]
    targets=torch.tensor(data['tracks'][START:END,columns],dtype=torch.float64)
    support=[]
    for side in 'LR':
        ids=np.flatnonzero((owner==idx[side+'_Foot']) & (True if running else rig.verts_world[:,2]<.009))
        if len(ids)<4:raise ValueError('Missing rigid boot support points')
        support.append(ids)
    all_ids=np.unique(np.r_[queries,*support]);lookup={int(v):i for i,v in enumerate(all_ids)}
    query_rows=torch.tensor([lookup[int(v)] for v in queries]);sole_rows=[torch.tensor([lookup[int(v)] for v in ids]) for ids in support]
    model=IKModel(proxy,camera,all_ids,k=1)
    previous=np.load(BASE/'conditioned_run_final/solve_24.npz')
    cycle=(frames-114)%28;R0=previous['R'][cycle];t0=previous['t'][cycle]
    Rstart,tstart=R0,t0
    if initial is not None:
        seed=np.load(initial)
        if not np.array_equal(seed['source_frames'],frames):raise ValueError('Initial motion must have matching source frames')
        Rstart,tstart=seed['R'],seed['t']
    if running:
        if fixed_schedule:
            saved=np.load(fixed_schedule/'running_schedule.npz')
            assert np.array_equal(saved['source_frames'],frames)
            phase,stance,clearance=[saved[k] for k in ['phase','stance','clearance']]
            run_prior=json.loads((fixed_schedule/'running_prior.json').read_text())
        else:phase,stance,clearance,run_prior=infer_schedule(rig,Rstart,tstart+rig.heads,frames,fps)
        stance_mask=torch.tensor(stance)
        clearance_target=torch.tensor(clearance)
        np.savez_compressed(OUT/'running_schedule.npz',phase=phase,stance=stance,
                            clearance=clearance,source_frames=frames)
        (OUT/'running_prior.json').write_text(json.dumps(run_prior,indent=2)+'\n')
    aa0,rt0=params_from_result(rig,Rstart,tstart)
    # Primary body and leg rotations are free to respond to the source.
    free_names=['Root','Hip','Waist','Spine01','Spine02','Head','L_Thigh','L_Foot','R_Thigh','R_Foot']
    free_ids=[idx[n] for n in free_names]
    bounds=np.deg2rad([[25,25,90],[25,25,45],[25,25,35],[25,25,35],[30,30,45],[45,45,80],
                      [100,35,45],[100,40,45],[100,35,45],[100,40,45]])
    if anatomical:
        bounds[0,:2]=np.deg2rad(15)
        bounds[[6,8],1:]=np.deg2rad([15,15])
    values=np.arctanh(np.clip(aa0[:,free_ids]/bounds,-.95,.95))
    raw=torch.tensor(values,requires_grad=True)
    roots=torch.tensor(rt0,requires_grad=True)
    knee_ids=[idx[s+'_Calf'] for s in 'LR'];knee0=np.clip(aa0[:,knee_ids,0]/np.deg2rad(140),.035,.95)
    knees=torch.tensor(np.log(knee0/(1-knee0)),requires_grad=True)
    # Anatomical arm frames use the repaired elbow and wrist, not legacy helpers.
    arms=[[idx[s+'_'+n] for n in ['Upperarm','ForearmRepair','HandRepair']] for s in 'LR']
    arm_raw=torch.zeros((T,2,3),dtype=torch.float64,requires_grad=True)
    abd_span=np.deg2rad(23 if anatomical else 55)
    swing_limit=np.deg2rad(80 if anatomical else 100)
    bend_min=np.deg2rad(45 if anatomical else 15)
    bend_span=np.deg2rad(80 if anatomical else 125)
    rest_frames=[(shoulder_frame(torch.tensor(rig.heads[e]-rig.heads[u])),
                  shoulder_frame(torch.tensor(rig.heads[h]-rig.heads[e]))) for u,e,h in arms]
    for j,(u,e,h) in enumerate(arms):
        direction=np.einsum('tji,tjk,k->ti',Rstart[:,idx['Spine02']],Rstart[:,u],rig.heads[e]-rig.heads[u])
        direction/=np.linalg.norm(direction,axis=1,keepdims=True)
        abd=np.clip(np.arcsin(abs(direction[:,0])),np.deg2rad(6),np.deg2rad(59))
        swing=np.arctan2(direction[:,1],-direction[:,2])
        upper=np.einsum('tij,j->ti',Rstart[:,u],rig.heads[e]-rig.heads[u]);fore=np.einsum('tij,j->ti',Rstart[:,e],rig.heads[h]-rig.heads[e])
        bend=np.arccos(np.clip(np.sum(upper*fore,axis=1)/np.linalg.norm(upper,axis=1)/np.linalg.norm(fore,axis=1),-1,1))
        arm_seed=np.c_[(abd-np.deg2rad(5))/abd_span,swing/swing_limit,(bend-bend_min)/bend_span]
        arm_seed[:,[0,2]]=np.log(np.clip(arm_seed[:,[0,2]],.03,.97)/(1-np.clip(arm_seed[:,[0,2]],.03,.97)))
        arm_seed[:,1]=np.arctanh(np.clip(arm_seed[:,1],-.95,.95))
        with torch.no_grad():arm_raw[:,j]=torch.tensor(arm_seed)
    free_bounds=torch.tensor(bounds);identity=torch.eye(3,dtype=torch.float64).expand(T,3,3)
    def pose():
        aa=torch.tanh(raw)*free_bounds
        flex=torch.sigmoid(knees)*np.deg2rad(140)
        abd=np.deg2rad(5)+torch.sigmoid(arm_raw[:,:,0])*abd_span
        swing=torch.tanh(arm_raw[:,:,1])*swing_limit
        bend=bend_min+torch.sigmoid(arm_raw[:,:,2])*bend_span
        mats={b:axis_angle_to_matrix(aa[:,j]) for j,b in enumerate(free_ids)}
        for j,b in enumerate(knee_ids):mats[b]=axis_angle_to_matrix(torch.stack([flex[:,j],flex[:,j]*0,flex[:,j]*0],-1))
        for j,(u,e,h) in enumerate(arms):
            sign=1 if j==0 else -1
            direction=torch.stack([sign*torch.sin(abd[:,j]),torch.cos(abd[:,j])*torch.sin(swing[:,j]),-torch.cos(abd[:,j])*torch.cos(swing[:,j])],-1)
            frame=shoulder_frame(direction);upper=frame@rest_frames[j][0].T;fore=bend_frame(frame,bend[:,j])@rest_frames[j][1].T
            mats[u]=upper;mats[e]=upper.transpose(1,2)@fore
        local=torch.stack([mats.get(b,identity) for b in range(rig.n_bones)],1)
        D=[];P=[]
        for b,parent in enumerate(rig.parents):
            if parent<0:D.append(local[:,b]);P.append(model.heads[b]+roots)
            else:D.append(D[parent]@local[:,b]);P.append(torch.einsum('tij,j->ti',D[parent],model.heads[b]-model.heads[parent])+P[parent])
        D=torch.stack(D,1);P=torch.stack(P,1)
        bone=model.bidx[:,0];moved=torch.einsum('tnij,nj->tni',D[:,bone],model.rest-model.heads[bone])+P[:,bone]
        v=moved@model.A_rot.T+model.A_t;c=v@model.R_wc.T+model.t_wc
        px=torch.stack([model.cx+model.f*c[:,:,0]/(-c[:,:,2]),model.cy-model.f*c[:,:,1]/(-c[:,:,2])],-1)
        return local,D,P,v,px,aa,flex,torch.stack([abd,swing,bend],-1)
    # Hold out point identities, not merely interleaved frames of fitted tracks.
    heldout=queries%5==0;training=torch.tensor(valid&~heldout[None],dtype=torch.float64)
    groups=[];inventory={}
    for bone in np.unique(owner[queries]):
        cols=np.flatnonzero(owner[queries]==bone)
        inventory[names[bone]]=dict(points=len(cols),accepted=int(valid[:,cols].sum()),heldout=int((valid[:,cols]&heldout[cols][None]).sum()))
        if training[:,cols].sum()>0:groups.append(torch.tensor(cols))
    right_leg_cols=np.flatnonzero(np.isin(owner[queries],[idx['R_Thigh'],idx['R_Calf'],idx['R_Foot']]))
    missing=torch.tensor(1-np.clip(valid[:,right_leg_cols].sum(1)/12,0,1),dtype=torch.float64)
    shift=np.arange(T)-14;usable=(shift>=0)&(shift<T);rows=torch.tensor(np.flatnonzero(usable));shifted=torch.tensor(shift[usable])
    optimizer=torch.optim.Adam([raw,roots,knees,arm_raw],lr=.022)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.001)
    history=[]
    for step in range(steps):
        optimizer.zero_grad();local,D,P,v,px,aa,flex,arm=pose()
        error=torch.nn.functional.huber_loss(px[:,query_rows],targets,reduction='none',delta=5).sum(-1)
        tracking=torch.stack([(error[:,g]*training[:,g]).sum()/training[:,g].sum() for g in groups]).mean()/500
        loss=tracking+0
        loss+=2*(local[2:]-2*local[1:-1]+local[:-2]).square().mean()
        loss+=20*((roots[2:]-2*roots[1:-1]+roots[:-2])/rig.diag).square().mean()
        loss+=.002*aa.square().mean()
        # Broad upright preference, not a frozen torso or a running template.
        up=D[:,idx['Spine02'],:,2]
        loss+=.2*torch.relu(np.cos(np.deg2rad(15 if anatomical else 25))-up[:,2]).square().mean()
        if anatomical:
            for side in 'LR':
                thigh,knee=[idx[side+'_'+part] for part in ['Thigh','Calf']]
                relative=torch.einsum('tji,tj->ti',D[:,idx['Hip']],P[:,knee]-P[:,thigh])
                lateral=relative[:,0]-(rig.heads[knee]-rig.heads[thigh])[0]
                loss+=20*(torch.relu(lateral.abs()-.025)/rig.diag).square().mean()
        if whole_body:
            loss+=posture_loss(observables(D,P,idx['Hip'],core_ids,offsets,masses))
        elif posture:
            forward=-D[:,idx['Spine02'],:,1]
            horizontal_right=torch.stack([-forward[:,1],forward[:,0],forward[:,0]*0],-1)
            horizontal_right=horizontal_right/torch.linalg.vector_norm(horizontal_right,dim=1,keepdim=True).clamp_min(1e-8)
            sideways=(up*horizontal_right).sum(1)
            loss+=100*torch.relu(sideways.abs()-np.sin(np.deg2rad(8))).square().mean()
            if running:loss+=20*sideways.square().mean()
        for ids in sole_rows:
            floor=v[:,ids,2].min(1).values if running else v[:,ids,2]
            loss+=(10000 if posture else 1000)*torch.relu(-floor).square().mean()/rig.diag**2
        run_loss=tracking*0
        if running:
            lowest=torch.stack([v[:,ids,2].min(1).values for ids in sole_rows],1)
            # Support must approach the floor; swing has a lower clearance bound.
            run_loss+=800*(lowest[stance_mask]/rig.diag).square().mean()
            run_loss+=1600*(torch.relu(clearance_target-lowest)/rig.diag).square().mean()
            forward=-D[:,idx['Hip'],:,1]
            forward=torch.cat([forward[:,:2],forward[:,:1]*0],1)
            forward=forward/torch.linalg.vector_norm(forward,dim=1,keepdim=True).clamp_min(1e-8)
            for j,side in enumerate('LR'):
                foot=P[:,idx[side+'_Foot']]
                velocity=(foot[1:]-foot[:-1])*fps
                contact=stance_mask[1:,j]&stance_mask[:-1,j]
                if material_contact:
                    boot=v[:,sole_rows[j]]
                    point=boot[:-1,:,2].detach().argmin(1)
                    times=torch.arange(T-1)
                    velocity=(boot[times+1,point]-boot[times,point])*fps
                belt_error=velocity[:,:2]+run_prior['belt_speed']*forward[:-1,:2]
                run_loss+=(1.5 if material_contact else .12)*(belt_error[contact]/rig.diag).square().mean()
                # Arm and thigh move in opposition in the body's sagittal plane.
                leg=P[:,idx[side+'_Calf']]-P[:,idx[side+'_Thigh']]
                sagittal=torch.atan2(-(leg*forward).sum(1),-leg[:,2])
                run_loss+=.5*torch.relu((arm[:,j,1]+.8*sagittal).abs()-.15).square().mean()
            run_loss+=.5*(arm[:,:,0]-np.deg2rad(12)).square().mean()
            run_loss+=.15*torch.relu((arm[:,:,2]-np.deg2rad(85)).abs()-np.deg2rad(20)).square().mean()
            # Penalize joint acceleration, including unobserved depth jitter.
            joints=P[:,[idx[s+'_'+p] for s in 'LR' for p in ['Calf','Foot','ForearmRepair','HandRepair']]]
            run_loss+=150*((joints[2:]-2*joints[1:-1]+joints[:-2])/rig.diag).square().mean()
            loss+=run_loss
        # Explicit fallback, never counted as observations of the far arm/leg.
        loss+=.35*(arm[rows,1]-arm[shifted,0]).square().mean()
        mirror=torch.tensor([1.,-1.,-1.])
        leg_diff=(aa[rows,8]-aa[shifted,6]*mirror).square().sum(1)+(flex[rows,1]-flex[shifted,0]).square()
        loss+=.12*(leg_diff*missing[rows]).mean()
        loss.backward();optimizer.step();schedule.step()
        if step%80==0 or step==steps-1:
            record={'step':step,'loss':float(loss.detach()),'tracking_loss':float(tracking.detach()),'running_loss':float(run_loss.detach()),'knee_peak_deg':np.degrees(flex.detach().numpy().max(0)).tolist()}
            history.append(record);print(record,flush=True)
    with torch.no_grad():local,D,P,v,px,aa,flex,arm=pose()
    R=D.numpy();t=P.numpy()-rig.heads
    np.savez_compressed(OUT/'motion.npz',R=R,t=t,fps=fps,source_frames=frames)
    np.savez_compressed(OUT/'controls.npz',local=local.numpy(),root=roots.detach().numpy(),arm_angles=arm.numpy(),knee_angles=flex.numpy())
    (OUT/'optimization_history.json').write_text(json.dumps(history,indent=2)+'\n')
    prediction=px[:,query_rows].numpy();err=np.linalg.norm(prediction-targets.numpy(),axis=-1)
    metrics={}
    with torch.no_grad():
        old_aa,old_root=params_from_result(proxy,R0,t0)
        old_px,_,_,_=model(torch.tensor(old_aa),torch.tensor(old_root))
    old_error=np.linalg.norm(old_px[:,query_rows].numpy()-targets.numpy(),axis=-1)
    for name in inventory:
        cols=owner[queries]==idx[name]
        metrics[name]={key:float(np.median(err[valid&cols[None]&mask[None]])) if (valid&cols[None]&mask[None]).any() else None for key,mask in [('training',~heldout),('heldout',heldout)]}
        selected=valid&cols[None]&heldout[None]
        metrics[name]['rejected_motion_heldout']=float(np.median(old_error[selected])) if selected.any() else None
    report=dict(status='motion_review_required',source_frames=[START,END],fps=fps,history=history,anatomical_profile=anatomical,posture_guard=posture,observation_inventory=inventory,
                segment_reprojection_px=metrics,knee_peak_degrees=np.degrees(flex.numpy().max(0)).tolist(),
                input_hashes={str(p):sha256(p) for p in [rig_path,track_path,Path(__file__),Path('experiments/running_motion_prior.py'),Path('experiments/salvage_body_posture.py'),Path('runs/salvage-pear/rig/turnaround/cameras.json'),BASE/'reference.mp4',BASE/'conditioned_run_final/solve_24.npz',*([initial] if initial else []),*([skin_path] if whole_body else []),*([fixed_schedule/'running_schedule.npz',fixed_schedule/'running_prior.json'] if fixed_schedule else [])]},
                method='Joint body/leg/arm fit to trusted rigid-segment points; source point IDs held out by modulo 5. Anatomical limits, temporal regularity and soft below-floor penalty; no skin strain, fixed stance targets or forced loop.',
                inferred='Right arm uses a 14-source-frame shifted left-arm prior. Right leg uses the same explicit prior only where fewer than 12 trusted leg observations exist.',
                limitations=['Single-view depth ambiguity remains.','Rigid segment assignment and anatomical axes are case-specific assumptions.','This take is not loop-closed or skin-qualified.','Pixel reprojection alone cannot establish convincing motion.'])
    if running:
        report['running_prior']=run_prior
        report['material_contact_velocity']=material_contact
        report['method']+=' Running variant adds inferred support/flight clearance, shared belt speed, arm-leg opposition and lateral posture centering.'
        report['limitations'].append('Running contact timing and flight are imposed priors; they are not independently observed.')
    report['whole_body_posture']=whole_body
    if whole_body:
        report['posture_contract']={'bones':CORE,'common_frame':'horizontal pelvis heading',
            'bone_sway_soft_limit_deg':4,'surface_axis_soft_limit_deg':3,
            'surface_regions':'fixed neutral pelvis, chest and head bands; exact weighted centroids',
            'bias':'penalize persistent mean lean for every segment and surface axis',
            'skin_sha256':sha256(skin_path),'fixed_schedule':str(fixed_schedule)}
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=320);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--anatomical',action='store_true');p.add_argument('--posture',action='store_true');p.add_argument('--initial',type=Path);p.add_argument('--running',action='store_true');p.add_argument('--material-contact',action='store_true');p.add_argument('--whole-body',action='store_true');p.add_argument('--fixed-schedule',type=Path)
    args=p.parse_args()
    if args.running and not (args.initial and args.anatomical and args.posture):p.error('--running requires --initial, --anatomical and --posture')
    if args.material_contact and not args.running:p.error('--material-contact requires --running')
    if args.whole_body and not (args.running and args.fixed_schedule):p.error('--whole-body requires --running and --fixed-schedule for a controlled comparison')
    OUT=args.out;main(args.steps,args.anatomical,args.posture,args.initial,args.running,args.material_contact,args.whole_body,args.fixed_schedule)
