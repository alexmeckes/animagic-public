"""Fixed-motion binding ablation for Salvage's upper-back leak and crotch seam."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.ik import params_from_result
from animagic.stages.contact_cleanup import fk
from animagic.stages.motion_quality import evaluate_mesh, sha256
from experiments.repair_salvage_skin import strain_report

OUT=Path('experiments/out/salvage_run_pilot/binding_repair')
SOURCE=Path('experiments/out/salvage_run_pilot/skin_refined')
MOTION=Path('experiments/out/salvage_run_pilot/whole_stride/solve_72.npz')


def smooth(a,b,x):
    u=np.clip((x-a)/(b-a),0,1);return u*u*(3-2*u)


def repair_weights(rig, crotch=False):
    w=rig.weights.copy();names=rig.bone_names
    roots=[names.index(s+'_Thigh') for s in 'LR'];leg=set(roots)
    for b,p in enumerate(rig.parents):
        if p in leg:leg.add(b)
    leg=sorted(leg);z=rig.verts_world[:,2];x=rig.verts_world[:,0]
    hip=float(rig.heads[roots,2].mean());length=float(np.mean([np.linalg.norm(rig.tails[b]-rig.heads[b]) for b in roots]))
    # Fade out leg influence above the thigh origins, keeping normal hip blends.
    taper=smooth(hip+.1*length,hip+.3*length,z)
    removed=w[:,leg].sum(1)*taper
    w[:,leg]*=(1-taper[:,None])
    other=w.copy();other[:,leg]=0
    sums=other.sum(1);nonempty=sums>1e-8
    w[nonempty]+=other[nonempty]/sums[nonempty,None]*removed[nonempty,None]
    w[~nonempty,names.index('Waist')]+=removed[~nonempty]
    if crotch:
        # Keep the central trouser saddle attached to the pelvis. Smoothly
        # taper to the existing leg weights, sharing identical seam positions.
        blend=(1-smooth(.005,.060,np.abs(x)))*smooth(.13,.21,z)*(1-smooth(.30,.40,z))
        w*=1-blend[:,None];w[:,names.index('Waist')]+=blend
    # No new vertex support above four influences: preserve strongest weights.
    keep=np.argsort(-w,axis=1)[:,:4];result=np.zeros_like(w)
    np.put_along_axis(result,keep,np.take_along_axis(w,keep,axis=1),axis=1)
    result/=result.sum(1,keepdims=True)
    return result,{'upper_leg_leak_vertices_changed':int((removed>1e-6).sum()),
                   'maximum_removed_leg_weight':float(removed.max()),'hip_height':hip,
                   'leg_exclusion_band':[hip+.1*length,hip+.3*length],
                   'crotch_blend':bool(crotch)}


def harmonic_repair(rig, reference):
    """Inpaint torso support from connected reliable neighbors, not tiny residual weights."""
    w=rig.weights.copy();names=rig.bone_names
    leg={names.index(side+'_Thigh') for side in 'LR'}
    for b,p in enumerate(rig.parents):
        if p in leg:leg.add(b)
    leg=sorted(leg);other=[b for b in range(rig.n_bones) if b not in leg]
    # Only bind-equivalent coincident copies are coupled; touching surfaces with
    # different original bindings do not authorize a weld.
    key=np.c_[np.round(rig.verts_world/(rig.diag*1e-7)),np.round(reference.weights/1e-6)]
    _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
    pos=rig.verts_world[first];base=w[first];n=len(first)
    e=np.unique(np.sort(inv[np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]])],axis=1),axis=0)
    length=np.linalg.norm(pos[e[:,0]]-pos[e[:,1]],axis=1);keep=length>rig.diag*1e-6;e,length=e[keep],length[keep]
    conduct=np.clip(np.median(length)/length,.05,20)
    adj=coo_matrix((np.r_[conduct,conduct],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr()
    lap=diags(np.asarray(adj.sum(1)).ravel())-adj
    leakage=base[:,leg].sum(1);z=pos[:,2]
    nonleg=base[:,other];nonleg=nonleg/np.maximum(nonleg.sum(1,keepdims=True),1e-9)
    confidence=np.where(leakage<.02,20.,np.maximum(1-leakage,.01)*.05)
    confidence[z<.34]=10000
    field=spsolve((diags(confidence)+2*lap).tocsc(),confidence[:,None]*nonleg)
    field=np.maximum(field,0);field/=np.maximum(field.sum(1,keepdims=True),1e-12)
    alpha=smooth(.34,.43,z);target=base.copy()
    target[:,leg]*=(1-alpha[:,None])
    mass=1-target[:,leg].sum(1)
    # Use the smooth field throughout the transition to prevent the nearly
    # empty original non-leg remainder from becoming an abrupt replacement.
    target[:,other]=((1-alpha[:,None])*nonleg+alpha[:,None]*field)*mass[:,None]
    target[z<=.34]=base[z<=.34]
    top=np.argsort(-target,axis=1)[:,:4];result=np.zeros_like(target)
    np.put_along_axis(result,top,np.take_along_axis(target,top,axis=1),axis=1);result/=result.sum(1,keepdims=True)
    return result[inv],{'method':'connected-surface harmonic torso support; bind-equivalent seam coupling',
                        'upper_leg_leak_vertices_changed':int(((z>.34)&(leakage>1e-6)).sum()),'transition_height':[.34,.43]}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rig=load_rig(SOURCE/'rig_data.npz');original=load_rig('runs/salvage-pear/rig/rig_data.npz')
    s=np.load(MOTION);R,t=s['R'],s['t'];aa,root=params_from_result(rig,R,t)
    # Discrete knee flexion probes on both sides, outside the run's pose range.
    probes=np.zeros((5,rig.n_bones,3))
    for k,(side,angle) in enumerate([('L',45),('R',45),('L',65),('R',65)],start=1):
        probes[k,rig.bone_names.index(side+'_Thigh'),0]=np.deg2rad(-angle/2)
        probes[k,rig.bone_names.index(side+'_Calf'),0]=np.deg2rad(angle)
        probes[k,rig.bone_names.index(side+'_Foot'),0]=np.deg2rad(-angle/2)
    pr,pt=fk(rig,probes,np.zeros((len(probes),3)));metrics={}
    for label in ['baseline','upper_leak','upper_leak_crotch','harmonic_torso']:
        weights,info=((rig.weights.copy(),{}) if label=='baseline' else
                      harmonic_repair(rig,original) if label=='harmonic_torso' else repair_weights(rig,crotch=label.endswith('crotch')))
        candidate=replace(rig,weights=weights);v=motion_vertices(candidate,R,t)
        with np.load(SOURCE/'rig_data.npz') as raw:data=dict(raw)
        np.savez_compressed(OUT/f'{label}.npz',**{**data,'weights':weights.astype(np.float32)})
        metrics[label]={'repair':info,'run':strain_report(original,v),
                       'held_out_knee_probes':strain_report(original,motion_vertices(candidate,pr,pt))}
        q=evaluate_mesh(candidate,dict(verts=np.r_[v,v[:1]],faces=rig.faces,fps=72,up='z'),playback='loop')
        (OUT/f'{label}_quality.json').write_text(json.dumps(q,indent=2)+'\n')
        print(label,json.dumps(metrics[label]),flush=True)
    report={'status':'needs_review','fixed_motion_sha256':sha256(MOTION),'rig_sha256':sha256(SOURCE/'rig_data.npz'),
            'metrics':metrics,'scope':'Static skin-weight changes only; exact same rotation/translation arrays, mesh and skeleton.',
            'held_out_poses':'Neutral; independent 45- and 65-degree knee bends on each side. Not used to choose weights.'}
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
