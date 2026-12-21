"""Fit one static four-influence weight table across saved run poses."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch

from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.blender_runner import run_script
from animagic.config import Settings
from experiments.repair_salvage_skin import OUT as SEED, CHAR, MOTION, dump, strain_report
from experiments.evaluate_skintokens_seams import patch_skin, compare_surface

OUT=Path('experiments/out/salvage_run_pilot/skin_refined')


def main(out_dir=OUT, source_rig=None, seed_dir=SEED, source_glb=None, pose_arrays=None):
    OUT, SEED = Path(out_dir), Path(seed_dir)
    source_rig = Path(source_rig) if source_rig else CHAR/'rig/rig_data.npz'
    source_glb = Path(source_glb) if source_glb else CHAR/'rig/rigged.glb'
    torch.set_num_threads(2); OUT.mkdir(parents=True,exist_ok=True)
    source=load_rig(source_rig); rig=load_rig(SEED/'rig_data.npz')
    if pose_arrays is None:
        before=np.load(MOTION/'solve.npz'); after=np.load('experiments/out/salvage_run_pilot/repaired_cycle/solve.npz')
        # Retain some independent full-take extreme poses alongside the contact edit.
        R=np.concatenate([before['R'][24:192:7],after['R']]);t=np.concatenate([before['t'][24:192:7],after['t']])
    else:
        R,t=pose_arrays
    _,first,inv=np.unique(np.round(rig.verts_world/(rig.diag*1e-7)).astype(np.int64),axis=0,return_index=True,return_inverse=True)
    rest=rig.verts_world[first]; n=len(rest);w0=rig.weights[first].copy(); original=source.weights[first]
    names={n:i for i,n in enumerate(rig.bone_names)}
    allowed=np.argsort(-w0,axis=1)[:,:4];active=np.zeros(n,bool);boots=np.zeros(n,bool)
    permitted=np.ones((n,4),bool)
    for i,(x,y,z) in enumerate(rest):
        side='L' if x>=0 else 'R'
        arm=[names[s+'_'+b] for s in 'LR' for b in ['Upperarm','UpperarmTwist01','UpperarmTwist02','ForearmRepair','HandRepair']]
        leg=[b for b,name in enumerate(rig.bone_names) if any(name.startswith(s+'_'+p) for s in 'LR' for p in ['Thigh','Calf','Foot','Toe'])]
        if original[i,arm].sum()>.1 and abs(x)>.17 and z>.45:
            # Keep the seeded shoulder/torso attachment support exactly; imposing
            # a different four-bone set creates discontinuities at region edges.
            permitted[i]=w0[i,allowed[i]]>1e-5;active[i]=True
        elif original[i,leg].sum()>.05 and z<.40:
            allowed[i]=([names[b] for b in ['Waist','L_Thigh','R_Thigh','Spine01']] if abs(x)<.025 and z>.15 else
                         [names[side+'_'+b] for b in ['Thigh','Calf','Foot']]+[names['Waist']]);active[i]=True
            if z<.075:
                w0[i]=0;w0[i,names[side+'_Foot']]=1;boots[i]=True;active[i]=False
    init=np.take_along_axis(w0,allowed,axis=1); init=init+1e-4;init/=init.sum(1,keepdims=True)
    raw=torch.tensor(np.log(init),requires_grad=True)
    transformed=np.einsum('tnkij,nkj->tnki',R[:,allowed],rest[:,None]-rig.heads[allowed])+(rig.heads[allowed]+t[:,allowed])
    tr=torch.tensor(transformed); fixed=torch.tensor(motion_vertices(replace(rig,weights=w0[inv]),R,t)[:,first])
    edge=np.unique(np.sort(inv[np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]])],axis=1),axis=0)
    length=np.linalg.norm(rest[edge[:,0]]-rest[edge[:,1]],axis=1);keep=(length>rig.diag*1e-6)&active[edge].any(1)
    edge=torch.tensor(edge[keep]); length=torch.tensor(length[keep]); mask=torch.tensor(active)
    opt=torch.optim.Adam([raw],lr=.055)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,240,eta_min=.002)
    initial=torch.tensor(init)
    allowed_mask=torch.tensor(permitted)
    for step in range(240):
        opt.zero_grad();w=raw.masked_fill(~allowed_mask,-1e9).softmax(1)
        v=(tr*w[None,:,:,None]).sum(2)
        v=torch.where(mask[None,:,None],v,fixed)
        length_now=torch.linalg.vector_norm(v[:,edge[:,0]]-v[:,edge[:,1]],dim=-1)
        strain=torch.relu(torch.abs(length_now/length-1)-.22).square()
        loss=25*strain.topk(min(100,len(edge)),dim=1).values.mean()+5*strain.mean()
        loss+=250*((v-fixed)/rig.diag).square().mean()+.04*(w-initial).square().mean()
        loss.backward();opt.step();scheduler.step()
        if step%80==0 or step==239:print(step,float(loss.detach()),'peak',float((length_now/length-1).abs().max().detach()),flush=True)
    with torch.no_grad():w=raw.masked_fill(~allowed_mask,-1e9).softmax(1).numpy()
    selected=np.zeros_like(w0);np.put_along_axis(selected,allowed,w,axis=1);selected[~active]=w0[~active]
    selected[selected<1e-4]=0;selected/=selected.sum(1,keepdims=True);weights=selected[inv]
    with np.load(source_rig) as z:data=dict(z)
    np.savez_compressed(OUT/'weights.npz',**{**data,'weights':weights.astype(np.float32)})
    patch_skin(source_glb,OUT/'rigged.glb',source,weights)
    run_script(Settings(),'export_rig_data',input=str(OUT/'rigged.glb'),out=str(OUT/'rig_data.npz'),log_path=OUT/'extract.log')
    new=motion_vertices(replace(rig,weights=weights),R,t)
    dump(OUT/'result.json',{'status':'needs_review','training_frames':len(R),'fixed_boot_vertices':int(boots.sum()),
        'surface_preservation':compare_surface(source_glb,OUT/'rigged.glb'),
        'strain_training':strain_report(source,new),'scope':'One static weight table, at most four influences, seam copies shared; no mesh or skeleton edits.'})
    print(OUT/'result.json',flush=True)


if __name__=='__main__':main()
