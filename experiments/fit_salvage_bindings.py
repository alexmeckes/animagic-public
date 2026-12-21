"""Fit static pelvis/leg bindings to a fixed stride; evaluate unseen knee poses."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import torch

from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import fk
from experiments.repair_salvage_bindings import OUT, SOURCE, MOTION
from experiments.repair_salvage_skin import strain_report


def main(out=OUT, boot_height=.11):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rig=load_rig(OUT/'harmonic_torso.npz');original=load_rig('runs/salvage-pear/rig/rig_data.npz')
    previous=load_rig(SOURCE/'rig_data.npz');motion=np.load(MOTION)
    key=np.c_[np.round(rig.verts_world/(rig.diag*1e-7)),np.round(original.weights/1e-6)]
    _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
    pos=rig.verts_world[first];w0=rig.weights[first];n=len(first)
    names={n:i for i,n in enumerate(rig.bone_names)}
    allowed=np.argsort(-w0,axis=1)[:,:4]
    active=(pos[:,2]>boot_height)&(pos[:,2]<.43)&(np.abs(pos[:,0])<.19)
    for i,(x,y,z) in enumerate(pos):
        if not active[i] or z>=.34:continue
        side='L' if x>=0 else 'R'
        allowed[i]=([names[b] for b in ['Waist','L_Thigh','R_Thigh','Spine01']] if abs(x)<.035 and z>.16 else
                    [names[side+'_'+b] for b in ['Thigh','Calf','Foot']]+[names['Waist']])
    init=np.take_along_axis(w0,allowed,axis=1)+1e-4;init/=init.sum(1,keepdims=True)
    raw=torch.tensor(np.log(init),requires_grad=True);mask=torch.tensor(active)
    R,t=motion['R'][::3],motion['t'][::3]
    transformed=np.einsum('tnkij,nkj->tnki',R[:,allowed],pos[:,None]-rig.heads[allowed])+(rig.heads[allowed]+t[:,allowed])
    transformed=torch.tensor(transformed);fixed=torch.tensor(motion_vertices(rig,R,t)[:,first])
    e=np.unique(np.sort(inv[np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]])],axis=1),axis=0)
    length=np.linalg.norm(pos[e[:,0]]-pos[e[:,1]],axis=1);keep=(length>rig.diag*1e-6)&active[e].any(1)
    edge=torch.tensor(e[keep]);length=torch.tensor(length[keep]);initial=torch.tensor(init)
    opt=torch.optim.Adam([raw],lr=.04);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,320,eta_min=.001)
    for step in range(320):
        opt.zero_grad();w=raw.softmax(1);v=(transformed*w[None,:,:,None]).sum(2)
        v=torch.where(mask[None,:,None],v,fixed)
        strain=torch.abs(torch.linalg.vector_norm(v[:,edge[:,0]]-v[:,edge[:,1]],dim=-1)/length-1)
        excess=torch.relu(strain-.22)
        loss=80*excess.square().topk(min(150,len(edge)),dim=1).values.mean()+80*excess.square().max()
        loss+=40*((v-fixed)/rig.diag).square().mean()+.03*(w-initial).square().mean()
        loss.backward();opt.step();schedule.step()
        if step%100==0 or step==319:print(step,float(loss.detach()),float(strain.max().detach()),flush=True)
    with torch.no_grad():w=raw.softmax(1).numpy()
    selected=np.zeros_like(w0);np.put_along_axis(selected,allowed,w,axis=1);selected[~active]=w0[~active]
    selected[selected<1e-5]=0;selected/=selected.sum(1,keepdims=True);weights=selected[inv]
    with np.load(SOURCE/'rig_data.npz') as data:payload=dict(data)
    np.savez_compressed(out/'fitted.npz',**{**payload,'weights':weights.astype(np.float32)})
    probes=np.zeros((5,rig.n_bones,3))
    for k,(side,angle) in enumerate([('L',45),('R',45),('L',65),('R',65)],start=1):
        probes[k,names[side+'_Thigh'],0]=np.deg2rad(-angle/2)
        probes[k,names[side+'_Calf'],0]=np.deg2rad(angle)
        probes[k,names[side+'_Foot'],0]=np.deg2rad(-angle/2)
    pr,pt=fk(rig,probes,np.zeros((5,3)))
    np.savez_compressed(out/'heldout_poses.npz',R=pr,t=pt,fps=24)
    metrics={}
    for label,model in [('baseline',previous),('fitted',replace(rig,weights=weights))]:
        metrics[label]={'run':strain_report(original,motion_vertices(model,motion['R'],motion['t'])),
                        'held_out_knee_probes':strain_report(original,motion_vertices(model,pr,pt))}
    (out/'fit_result.json').write_text(json.dumps({'status':'needs_review','metrics':metrics,'training_frames':28,'heldout_probes_used_for_fit':False,'skeleton_and_motion_changed':False,'preserved_original_weights_at_or_below_z':boot_height},indent=2)+'\n')
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--boot-height', type=float, default=.11)
    args=parser.parse_args()
    main(args.out, args.boot_height)
