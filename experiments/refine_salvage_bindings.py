"""Fit full hip support with fixed boots and explicit multi-pose calibration."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import fk
from animagic.stages.motion_quality import sha256
from experiments.repair_salvage_bindings import OUT, MOTION
from experiments.repair_salvage_bindings import smooth
from experiments.repair_salvage_skin import strain_report

SEED=OUT/'boots_preserved/fitted.npz'


def pose_set(rig, specs):
    angles=np.zeros((len(specs),rig.n_bones,3))
    for frame, chains in enumerate(specs):
        for side, hip, knee, ankle, spread in chains:
            for bone, value in [('Thigh',hip),('Calf',knee),('Foot',ankle)]:
                angles[frame,rig.bone_names.index(side+'_'+bone),0]=np.deg2rad(value)
            angles[frame,rig.bone_names.index(side+'_Thigh'),1]=np.deg2rad(spread)
    return fk(rig,angles,np.zeros((len(specs),3)))


def main(out, calibration=True, seed=SEED, release_cuffs=False, attach_cuffs=False, couple_cuffs=False):
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    rig=load_rig(seed);original=load_rig('runs/salvage-pear/rig/rig_data.npz')
    previous=rig
    if attach_cuffs:
        # Verified separate boot shells overlap the trouser hem in neutral.
        # Move this entire overlap together; blend on the trouser surface above
        # it instead of trying to preserve each shell's independent old weights.
        x,z=rig.verts_world[:,0],rig.verts_world[:,2]
        if np.any((z<.12)&(np.abs(x)<.025)):
            raise ValueError('Ambiguous central geometry in cuff attachment band')
        w=rig.weights.copy();blend=1-smooth(.12,.18,z)
        w*=1-blend[:,None]
        for side,mask in [('L',x>=0),('R',x<0)]:w[:,rig.bone_names.index(side+'_Foot')]+=blend*mask
        top=np.argsort(-w,axis=1)[:,:4];limited=np.zeros_like(w)
        np.put_along_axis(limited,top,np.take_along_axis(w,top,axis=1),axis=1);limited/=limited.sum(1,keepdims=True)
        rig=replace(rig,weights=limited)
    motion=np.load(MOTION)
    key=np.c_[np.round(rig.verts_world/(rig.diag*1e-7)),np.round(original.weights/1e-6)]
    _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
    pos=rig.verts_world[first];w0=rig.weights[first]
    # Include the whole hip circumference, not an arbitrary x-width crop.
    protected_height=.12 if attach_cuffs else .075 if release_cuffs else .11
    active=(pos[:,2]>protected_height)&(pos[:,2]<.43)
    allowed=np.argsort(-w0,axis=1)[:,:4]
    if release_cuffs or attach_cuffs:
        # Retain the genuinely rigid lower boot. Let its upper transition use
        # its own leg chain, never arbitrary zero-weight top-four tie entries.
        for i,(x,y,z) in enumerate(pos):
            if active[i] and z<.16:
                side='L' if x>=0 else 'R'
                allowed[i]=[rig.bone_names.index(side+'_'+b) for b in ['Foot','Calf','Thigh']]+[rig.bone_names.index('Waist')]
    init=np.take_along_axis(w0,allowed,axis=1)+1e-5;init/=init.sum(1,keepdims=True)
    train_specs=[[(s,h,k,a,0)] for s in 'LR' for h,k,a in
                 [(-20,40,-20),(-30,60,-30),(25,15,-10),(0,0,20)]]
    cr,ct=pose_set(rig,train_specs)
    R,t=motion['R'][::3],motion['t'][::3]
    if calibration:R,t=np.r_[R,cr],np.r_[t,ct]
    transformed=torch.tensor(np.einsum('tnkij,nkj->tnki',R[:,allowed],pos[:,None]-rig.heads[allowed])+
                             (rig.heads[allowed]+t[:,allowed]))
    fixed=torch.tensor(motion_vertices(rig,R,t)[:,first])
    e=np.unique(np.sort(inv[np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]])],axis=1),axis=0)
    length=np.linalg.norm(pos[e[:,0]]-pos[e[:,1]],axis=1)
    keep=(length>rig.diag*1e-6)&active[e].any(1)
    edge=torch.tensor(e[keep]);length=torch.tensor(length[keep]);mask=torch.tensor(active)
    baseline=torch.abs(torch.linalg.vector_norm(fixed[:,edge[:,0]]-fixed[:,edge[:,1]],dim=-1)/length-1)
    pairs=[]
    if couple_cuffs:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        _,geoinv=np.unique(np.round(pos/(rig.diag*1e-7)),axis=0,return_inverse=True)
        ge=geoinv[e]
        _,components=connected_components(coo_matrix((np.ones(len(ge)),(ge[:,0],ge[:,1])),shape=(geoinv.max()+1,geoinv.max()+1)).tocsr(),directed=False)
        labels=components[geoinv];pants=[];boots=[]
        for label in np.unique(labels):
            ids=np.flatnonzero(labels==label);z=pos[ids,2]
            if z.min()<.001 and z.max()<.13:boots.extend(ids.tolist())
            if .05<z.min()<.12 and z.max()>.4:pants.extend(ids.tolist())
        if not pants or not boots:raise ValueError('Expected inspected trouser and boot shells')
        for sign in [1,-1]:
            b=np.array([i for i in boots if .075<pos[i,2] and sign*pos[i,0]>0])
            p=np.array([i for i in pants if pos[i,2]<.14 and sign*pos[i,0]>0])
            for src,dst in [(b,p),(p,b)]:
                distance,near=cKDTree(pos[dst]).query(pos[src])
                pairs.extend((int(i),int(dst[j])) for i,j,d in zip(src,near,distance) if d<.02)
        pairs=np.unique(np.sort(pairs,axis=1),axis=0)
        if not len(pairs) or not np.array_equal(allowed[pairs[:,0]],allowed[pairs[:,1]]):raise ValueError('Cuff pairs require matching own-leg support')
        pairs=torch.tensor(pairs)
    raw=torch.tensor(np.log(init),requires_grad=True);initial=torch.tensor(init)
    opt=torch.optim.Adam([raw],lr=.025)
    steps=1000 if couple_cuffs else 900 if attach_cuffs else 700 if release_cuffs else 400
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0005)
    for step in range(steps):
        opt.zero_grad();w=raw.softmax(1)
        v=torch.where(mask[None,:,None],(transformed*w[None,:,:,None]).sum(2),fixed)
        strain=torch.abs(torch.linalg.vector_norm(v[:,edge[:,0]]-v[:,edge[:,1]],dim=-1)/length-1)
        excess=torch.relu(strain-(.18 if release_cuffs else .22))
        loss=80*excess.square().topk(min(150,len(edge)),dim=1).values.mean()+80*excess.square().max()
        # Penalize distributed damage and per-edge regressions as well as peaks.
        loss+=20*strain.square().mean()+60*torch.relu(strain-baseline-.01).square().mean()
        loss+=40*((v-fixed)/rig.diag).square().mean()+.03*(w-initial).square().mean()
        if release_cuffs:
            cuff=torch.tensor(active&(pos[:,2]<.105))
            loss+=.2*(1-w[cuff,0]).square().mean()
        if couple_cuffs:
            loss+=100*(w[pairs[:,0]]-w[pairs[:,1]]).square().mean()+20*(w[pairs[:,0]]-w[pairs[:,1]]).square().max()
        loss.backward();opt.step();scheduler.step()
        if step%100==0 or step==steps-1:print(step,float(loss.detach()),float(strain.max().detach()),flush=True)
    w=raw.detach().softmax(1).numpy();selected=np.zeros_like(w0)
    np.put_along_axis(selected,allowed,w,axis=1);selected[~active]=w0[~active]
    selected[selected<1e-7]=0;selected/=selected.sum(1,keepdims=True);weights=selected[inv]
    with np.load(seed) as data:payload=dict(data)
    np.savez_compressed(out/'fitted.npz',**{**payload,'weights':weights.astype(np.float32)})
    candidate=replace(rig,weights=weights)
    old=np.load(OUT/'boots_preserved/heldout_poses.npz')
    np.savez_compressed(out/'heldout_poses.npz',**dict(old))
    # Frozen before the fit: combinations/axes absent from calibration.
    test_specs=[[],[('L',-35,70,-35,0),('R',-35,70,-35,0)],
                [('L',-25,55,-15,12),('R',15,20,-10,-8)],
                [('R',-25,55,-15,-12),('L',15,20,-10,8)],
                [('L',10,35,-20,0),('R',10,35,-20,0)]]
    tr,tt=pose_set(rig,test_specs);np.savez_compressed(out/'challenge_poses.npz',R=tr,t=tt,fps=24)
    metrics={}
    for name,model in [('previous',previous),('candidate',candidate)]:
        metrics[name]={label:strain_report(original,motion_vertices(model,r,translation)) for label,r,translation in
                       [('run',motion['R'],motion['t']),('development_knees',old['R'],old['t']),('challenge_poses',tr,tt)]}
    report={'status':'needs_review','metrics':metrics,'seed_sha256':sha256(seed),'motion_sha256':sha256(MOTION),
            'calibration_enabled':calibration,'calibration_specs':train_specs if calibration else [],'challenge_specs':test_specs,
            'challenge_used_for_fit':False,'active_vertices':int(active[inv].sum()),
            'fixed_motion':True,'fixed_skeleton':True,'protected_height':protected_height,'release_cuffs':release_cuffs,
            'attach_cuffs':attach_cuffs,'fixed_sole_weight_max_change':float(np.abs(weights[pos[inv,2]<=.075]-previous.weights[pos[inv,2]<=.075]).max()),
            'coupled_cuff_pairs':len(pairs),'couple_cuffs':couple_cuffs,
            'protected_weight_max_change':float(np.abs(weights[pos[inv,2]<=protected_height]-rig.weights[pos[inv,2]<=protected_height]).max())}
    (out/'refinement_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT/'full_hip_multipose')
    parser.add_argument('--run-only',action='store_true');parser.add_argument('--seed',type=Path,default=SEED)
    parser.add_argument('--release-cuffs',action='store_true');parser.add_argument('--attach-cuffs',action='store_true')
    parser.add_argument('--couple-cuffs',action='store_true');args=parser.parse_args()
    if args.couple_cuffs and not args.release_cuffs:parser.error('--couple-cuffs requires --release-cuffs')
    main(args.out,not args.run_only,args.seed,args.release_cuffs,args.attach_cuffs,args.couple_cuffs)
