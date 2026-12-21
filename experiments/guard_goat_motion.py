"""Bounded motion-space repair trial; keep failed outcomes as evidence."""
import json
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from animagic import bvh,vcache
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.stages.ik import IKModel,params_from_result
from animagic.stages.contact_cleanup import fk,paw_groups,runs,support_weights
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.motion_quality import evaluate_mesh,check_export
from animagic.stages.export import export_skeletal
from experiments.repair_goat_surface import OUT


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--polish',action='store_true');parser.add_argument('--final',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2)
    out=OUT/('motion_guard_final' if args.final else 'motion_guard_polish' if args.polish else 'motion_guard');out.mkdir(parents=True,exist_ok=True)
    rig=load_rig(OUT/'rig_data.npz');source=OUT/('motion_guard_polish/anim.bvh' if args.final else 'motion_guard/anim.bvh' if args.polish else 'motion/solve.bvh')
    motion=bvh.load(source);P,D=bvh.forward_kinematics(motion);order=[motion.index(n) for n in rig.bone_names]
    local,root=params_from_result(rig,D[:,order],P[:,order]-rig.heads)
    T,fps=len(local),motion.fps;scale=rig.diag;floor=rig.verts_world[:,2].min()
    # Preserve recovered motion until a declared stop, as in the earlier goat
    # repair. This is authored cleanup, not evidence of a clean generated ending.
    settle,hold=round(6*fps),round(6.75*fps)
    u=np.clip((np.arange(T)-settle)/(hold-settle),0,1);u=u*u*(3-2*u)
    for b in range(rig.n_bones):
        q=Rotation.from_rotvec(local[:,b]);target=Rotation.from_rotvec(local[hold:,b]).mean()
        local[:,b]=(q*Rotation.from_rotvec((q.inv()*target).as_rotvec()*u[:,None])).as_rotvec()
    root=root*(1-u[:,None])+np.median(root[hold:],axis=0)*u[:,None]
    if args.polish:
        # Smooth the recovered trajectory once, before reprojecting constraints.
        # Quaternion signs are unwrapped before filtering to avoid antipodal jumps.
        for b in range(rig.n_bones):
            q=Rotation.from_rotvec(local[:,b]).as_quat()
            for i in range(1,T):
                if q[i]@q[i-1]<0:q[i]*=-1
            q=gaussian_filter1d(q,1.5,axis=0);q/=np.linalg.norm(q,axis=1,keepdims=True)
            local[:,b]=Rotation.from_quat(q).as_rotvec()
        root=gaussian_filter1d(root,1.5,axis=0)
        local[hold:]=local[hold];root[hold:]=root[hold]
    R,t=fk(rig,local,root);seed=motion_vertices(rig,R,t)
    groups=paw_groups(rig);leg_ids=sorted(set(b for g in groups for b in g['bones']))
    edges=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0)
    leg_vertices=np.unique(np.concatenate([g['collision_idx'] for g in groups]));edges=edges[np.isin(edges,leg_vertices).all(1)]
    lengths=np.linalg.norm(rig.verts_world[edges[:,0]]-rig.verts_world[edges[:,1]],axis=-1)
    edges,lengths=edges[lengths>scale*1e-6],lengths[lengths>scale*1e-6]
    strain=np.abs(np.linalg.norm(seed[:,edges[:,0]]-seed[:,edges[:,1]],axis=-1)/lengths-1)
    monitored=np.ones(len(edges),bool) if args.final else strain.max(0)>.10;edges,lengths=edges[monitored],lengths[monitored]
    soles=[]
    for g in groups:
        sole=g['vert_idx'];sole=sole[rig.verts_world[sole,2]<=rig.verts_world[sole,2].min()+.006*scale]
        soles.append(sole)
    ids=np.unique(np.concatenate([edges.ravel(),*soles]));index={int(v):i for i,v in enumerate(ids)}
    cam=PinholeCamera.from_blender(json.load(open('runs/goat-fresh/rig/turnaround/cameras.json'))['cameras']['side_high'])
    model=IKModel(rig,cam,ids)
    fixed=torch.tensor(local);rt=torch.tensor(root);frame=torch.tensor(np.minimum(np.arange(T),hold))
    delta=torch.zeros((hold+1,len(leg_ids),3),dtype=torch.float64,requires_grad=True)
    lift=torch.zeros(hold+1,dtype=torch.float64,requires_grad=True)
    up=torch.tensor(np.linalg.solve(rig.arm_world[:3,:3],[0,0,scale]))
    edge=torch.tensor([[index[int(a)],index[int(b)]] for a,b in edges]);length=torch.tensor(lengths)
    expected=torch.tensor(seed[:,ids]);contacts=[]
    for sole in soles:
        si=torch.tensor([index[int(v)] for v in sole]);c=seed[:,sole].mean(1);low=seed[:,sole,2].min(1)
        planted=low<=floor+.02*scale
        for a,b in runs(planted):
            if b-a<round(.15*fps):planted[a:b]=False
        planted[hold:]=True
        target=c[:,:2].copy()
        for a,b in runs(planted):target[a:b]=np.median(c[a:b,:2],axis=0)
        contacts.append((si,torch.tensor(planted),torch.tensor(target),torch.tensor(support_weights(planted,fps))))
    opt=torch.optim.Adam([delta,lift],lr=.015);started=time.monotonic()
    def pose():
        correction=np.deg2rad(75)*torch.tanh(delta)[frame]
        aa=fixed.clone();aa[:,leg_ids]+=correction
        height=.08*torch.tanh(lift)[frame]
        return aa,rt+height[:,None]*up,correction
    def closure():
        opt.zero_grad();aa,rr,corr=pose();_,v,_,_=model(aa,rr)
        relative=(v[:,edge[:,0]]-v[:,edge[:,1]]).norm(dim=-1)/length
        excess=torch.relu((relative-1).abs()-(.18 if args.polish or args.final else .22)).square()
        loss=100*excess.mean()+100*excess.topk(max(1,len(edge)//10),dim=1).values.mean()
        if args.final:
            loss+=1000*torch.logsumexp(excess.flatten()*10000,dim=0)/10000
        loss+=10*((v-expected)/scale).square().mean()+.02*corr.square().mean()
        loss+=2*(aa[2:]-2*aa[1:-1]+aa[:-2]).square().mean()
        loss+=100*((rr[2:]-2*rr[1:-1]+rr[:-2])/scale).square().mean()
        if args.polish or args.final:
            acceleration=(v[2:]-2*v[1:-1]+v[:-2]).norm(dim=-1)*fps**2/scale
            abrupt=torch.relu(acceleration/18.-1).square()
            loss+=100*abrupt.topk(max(1,len(ids)//10),dim=1).values.mean()
        loss+=50000*(torch.relu(floor+.0001*scale-v[:,:,2].min(1).values)/scale).square().mean()
        for si,planted,target,support in contacts:
            foot=v[:,si];center=foot.mean(1)
            if planted.any():loss+=5000*((center[planted,:2]-target[planted])/scale).square().mean()
            plane=((foot[:,:,2]-floor)/scale).square().mean(1)
            loss+=5000*(plane*support).mean()
        loss.backward();return loss
    for i in range(160):
        loss=closure();opt.step()
        if i%40==0:print('motion guard',i,float(loss.detach()),flush=True)
    opt=torch.optim.LBFGS([delta,lift],lr=.5,max_iter=60,line_search_fn='strong_wolfe');opt.step(closure)
    aa,rr,_=pose();angles,translation=aa.detach().numpy(),rr.detach().numpy()
    R,t=fk(rig,angles,translation);vertices=motion_vertices(rig,R,t)
    if args.polish or args.final:
        needed=np.maximum(0,floor+.00001*scale-vertices[:,:,2].min(1))
        clearance=np.maximum(needed,gaussian_filter1d(maximum_filter1d(needed,size=5),1))
        clearance[hold:]=clearance[hold:].max()
        translation+=clearance[:,None]*np.linalg.solve(rig.arm_world[:3,:3],[0,0,1.])
        R,t=fk(rig,angles,translation);vertices=motion_vertices(rig,R,t)
    bvh.write(build_bvh(rig,R,t,fps),out/'anim.bvh')
    vcache.save(out/'solver_bake.npz',vertices,rig.faces,fps=fps,up='z')
    export=export_skeletal(Settings(),OUT/'rigged.glb',out/'anim.bvh',out,preview=False,bake_npz=out/'bake.npz',log_dir=out)
    quality=check_export(Settings(),OUT/'rig_data.npz',{'glb':export['out']},out/'quality',frames=T,fps=fps,playback='one-shot',expected=out/'bake.npz')
    result={'status':quality['status'],'quality':quality,'seconds':time.monotonic()-started,
            'authored_settle_seconds':[6,6.75],'monitored_edges':len(edges),
            'body_rotations':('Quaternion-smoothed with sigma 1.5 frames before constraint projection' if args.polish else 'preserved through the authored settle; only leg rotations and vertical root height optimized'),
            'guard':'One bounded attempt, 160 Adam and 60 LBFGS iterations; no per-frame manual edits.'}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('FINAL GUARD',quality['status'],quality['artifacts']['glb']['failed_checks'],flush=True)


if __name__=='__main__':main()
