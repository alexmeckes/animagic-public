"""Condition the reconstructed run for skin deformation and stance support."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from animagic import bvh
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.ik import IKModel,params_from_result
from animagic.stages.fit import build_bvh
from experiments.solve_salvage_stride import design
from experiments.repair_salvage_skin import strain_report

BASE=Path('experiments/out/salvage_run_pilot')
SKIN=BASE/'binding_repair/cuff_lined';OUT=BASE/'conditioned_run'


def main(initial=None, steps=480):
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    rig=load_rig(SKIN/'rig_data.npz');original=load_rig('runs/salvage-pear/rig/rig_data.npz')
    mapping=np.load(SKIN/'source_vertex_mapping.npy')
    motion=np.load(BASE/'whole_stride/grounded/solve.npz');local,root=params_from_result(rig,motion['R'],motion['t'])
    duration=len(local)/72.;phase=np.arange(57)/56
    local_curve=CubicSpline(np.arange(85)/84,np.r_[local,local[:1]],axis=0,bc_type='periodic')
    root_curve=CubicSpline(np.arange(85)/84,np.r_[root,root[:1]],axis=0,bc_type='periodic')
    sample=np.arange(56)/56;aa0=torch.tensor(local_curve(sample));rt0=torch.tensor(root_curve(sample))
    cam=PinholeCamera.from_blender(json.loads(Path('runs/salvage-pear/rig/turnaround/cameras.json').read_text())['cameras']['side_high'])
    model=IKModel(rig,cam,np.arange(len(rig.verts_world)))
    with torch.no_grad():_,before,_,_=model(aa0,rt0)
    chains=[[rig.bone_names.index(s+'_'+part) for part in ['Thigh','Calf','Foot']] for s in 'LR']
    floor=rig.verts_world[:,2].min();diag=rig.diag
    soles=[np.flatnonzero((rig.weights[:,chain[2]]>.7)&(rig.verts_world[:,2]<floor+.006*diag)) for chain in chains]
    metadata=json.loads((BASE/'whole_stride/result.json').read_text());belt=metadata['belt_speed'];centers=metadata['stance_centers_source_phase']
    targets=[];support=[];strength=[];swing=[]
    for j,ids in enumerate(soles):
        distance=(sample*28-centers[j]+14)%28-14;core=np.abs(distance)<=3
        u=np.clip((np.abs(distance)-3)/2,0,1);strength.append(torch.tensor(1-u*u*(3-2*u)));support.append(torch.tensor(core))
        swing.append(torch.tensor(u*u*(3-2*u)))
        center=before[:,ids].mean(1).numpy();target=center.copy()
        target[:,0]=np.median(center[core,0]);target[:,1]=np.mean(center[core,1])+belt*distance/24
        target[:,2]=floor+.0003*diag+np.mean(rig.verts_world[ids,2]-floor);targets.append(torch.tensor(target))
    e=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0)
    lengths=np.linalg.norm(rig.verts_world[e[:,0]]-rig.verts_world[e[:,1]],axis=1)
    lower=(rig.verts_world[:,2]<.43)&(rig.verts_world[:,2]>.075)
    keep=(lengths>diag*1e-6)&lower[e].any(1);edge=torch.tensor(e[keep]);length=torch.tensor(lengths[keep])
    coeff=torch.zeros((11,17),dtype=torch.float64,requires_grad=True)
    if initial is not None:
        with torch.no_grad():coeff.copy_(torch.tensor(np.load(initial)['coeff']))
    bounds=torch.tensor(np.r_[np.deg2rad([20,10,10,20,30,15,15]*2),[.025,.008,.045]])
    def pose(ph):
        basis=torch.tensor(design(ph,harmonics=5));a=torch.tensor(local_curve(ph));r=torch.tensor(root_curve(ph))
        delta=torch.tanh(basis@coeff)*bounds
        for j,(hip,knee,foot) in enumerate(chains):
            d=delta[:,j*7:j*7+7];a[:,hip]=a[:,hip]+d[:,:3]
            # Smooth anatomical bounds: a hard clamp creates a velocity kink
            # whenever a knee reaches full extension between training samples.
            angle=torch.nn.functional.softplus(a[:,knee,0]+d[:,3],beta=30)
            a[:,knee,0]=np.pi/2-torch.nn.functional.softplus(np.pi/2-angle,beta=30)
            a[:,foot]=a[:,foot]+d[:,4:]
        r=r+delta[:,14:];px,v,D,P=model(a,r)
        return a,r,v,D,P
    opt=torch.optim.Adam([coeff],lr=.012 if initial is not None else .025);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0005)
    fps=56/duration;history=[]
    for step in range(steps):
        opt.zero_grad();a,r,v,D,P=pose(sample)
        strain=torch.abs(torch.linalg.vector_norm(v[:,edge[:,0]]-v[:,edge[:,1]],dim=-1)/length-1)
        excess=torch.relu(strain-.21)
        loss=4000*excess.square().max()+200*excess.square().topk(min(100,len(edge)),dim=1).values.mean()
        loss+=100*((v-before)/diag).square().mean()+2*(a-aa0).square().mean()
        loss+=100000*torch.relu(floor+.0001*diag-v[:,:,2].min(1).values).square().mean()/diag**2
        for j,ids in enumerate(soles):
            foot=v[:,ids];center=foot.mean(1);weight=strength[j];core=support[j]
            loss+=15000*(((center-targets[j])/diag).square().sum(1)*weight).mean()
            relative=torch.tensor(rig.verts_world[ids]-rig.verts_world[ids].mean(0))
            loss+=20000*(((foot-center[:,None]-relative)/diag).square().mean((1,2))*weight).mean()
            spread=(foot[:,:,2].max(1).values-foot[:,:,2].min(1).values)/diag
            loss+=100000*(torch.relu(spread-.005).square()*weight).mean()
            clearance=(foot[:,:,2].min(1).values-floor)/diag
            loss+=100000*(torch.relu(.009*swing[j]-clearance).square()).mean()
            loss+=200000*torch.relu(clearance[core]-.003).square().max()
            velocity=(torch.roll(center,-1,0)-center)*fps;both=core&torch.roll(core,-1,0)
            slip=torch.linalg.vector_norm((velocity[both,:2]-torch.tensor([0.,belt]))/diag,dim=1)
            loss+=10000*slip.square().mean()+20000*torch.relu(slip.max()-.035).square()
            knee=chains[j][1]
            loss+=20*torch.relu(.85*aa0[:,knee,0].max()-a[:,knee,0].max()).square()
        accel=torch.linalg.vector_norm((torch.roll(v,-1,0)-2*v+torch.roll(v,1,0))*fps**2/diag,dim=-1)
        loss+=.2*torch.relu(accel-14).square().mean()+.5*torch.relu(accel.max()-16).square()
        loss.backward();opt.step();schedule.step()
        if step%80==0 or step==steps-1:
            item={'step':step,'loss':float(loss.detach()),'strain_peak_pct':float(strain.max().detach()*100),'acceleration_pct_diag_s2':float(accel.max().detach()*100)}
            history.append(item);print(item,flush=True)
    np.savez_compressed(OUT/'controls.npz',coeff=coeff.detach().numpy(),bounds=bounds.numpy())
    reports={}
    for rate in [24,72,144]:
        ph=np.arange(round(duration*rate))/round(duration*rate)
        with torch.no_grad():a,r,v,D,P=pose(ph)
        R=D.numpy();t=P.numpy()-rig.heads
        np.savez_compressed(OUT/f'solve_{rate}.npz',R=R,t=t,fps=rate)
        reports[str(rate)]={'original_region_strain':strain_report(original,v.numpy()[:,mapping]),
                           'knee_range_deg':{s:np.rad2deg([a[:,chains[j][1],0].min(),a[:,chains[j][1],0].max()]).tolist() for j,s in enumerate('LR')}}
        if rate==72:bvh.write(build_bvh(rig,np.r_[R,R[:1]],np.r_[t,t[:1]],72),OUT/'run.bvh')
    (OUT/'conditioning_result.json').write_text(json.dumps({'history':history,'results':reports,'belt_speed':belt,'stance_centers':centers,
        'scope':'Fixed repaired skin/geometry; bounded periodic corrections to hip, knee, ankle and root. Original upper-body local rotations preserved.'},indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--initial',type=Path);parser.add_argument('--steps',type=int,default=480)
    args=parser.parse_args();OUT=args.out;main(args.initial,args.steps)
