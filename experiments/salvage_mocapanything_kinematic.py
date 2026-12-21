"""Fit fixed-length FK to frozen MoCapAnything positions; no video/model rerun."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.stages.ik import axis_angle_to_matrix
from animagic.stages.fit import build_bvh
from animagic import bvh as bvhlib

BASE=ROOT/'experiments/out/salvage_mocapanything_corrected'
OUT=ROOT/'experiments/out/salvage_mocapanything_kinematic'
RIG=ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz'
CONFIG=dict(position=1.,initial_rotation_prior=0.0002,rotation_acceleration=0.001,
            max_iterations=160,history_size=30,tolerance_grad=1e-9,tolerance_change=1e-12)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


def minimal_rotation(a,b):
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
    v=np.cross(a,b);c=float(np.clip(a@b,-1,1));s=np.linalg.norm(v)
    if s<1e-9:
        if c>0:return np.eye(3)
        axis=np.eye(3)[np.argmin(abs(a))];axis=np.cross(a,axis);axis/=np.linalg.norm(axis)
        return Rotation.from_rotvec(axis*np.pi).as_matrix()
    return Rotation.from_rotvec(v/s*np.arctan2(s,c)).as_matrix()


def initialize(heads,parents,target):
    """Branch Wahba alignment; single-child minimum swing from parent's frame.

    Only child-head directions are observations. Leaf local orientation is identity
    (a reference-pose prior), not a recovered hand, head or toe orientation.
    """
    T,J=target.shape[:2];global_r=np.tile(np.eye(3),(T,J,1,1));local=global_r.copy()
    for t in range(T):
        for j,p in enumerate(parents):
            child=np.flatnonzero(parents==j)
            parent=np.eye(3) if p<0 else global_r[t,p]
            if len(child)==0:D=parent
            else:
                a=heads[child]-heads[j];b=target[t,child]-target[t,j]
                valid=(np.linalg.norm(a,axis=1)>1e-8)&(np.linalg.norm(b,axis=1)>1e-8)
                a=a[valid];b=b[valid]
                if len(a)==0:D=parent
                elif len(a)==1:D=minimal_rotation(parent@a[0],b[0])@parent
                else:
                    a=a/np.linalg.norm(a,axis=1,keepdims=True);b=b/np.linalg.norm(b,axis=1,keepdims=True)
                    u,_,vt=np.linalg.svd(a.T@b)
                    D=vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
            global_r[t,j]=D;local[t,j]=parent.T@D
    return local


def fk(local,heads,parents):
    g=[];p=[]
    for j,parent in enumerate(parents):
        if parent<0:g.append(local[:,j]);p.append(heads[j].expand(local.shape[0],3))
        else:
            g.append(g[parent]@local[:,j])
            p.append(p[parent]+(g[parent]@(heads[j]-heads[parent])[None,:,None]).squeeze(-1))
    return torch.stack(p,1),torch.stack(g,1)


def fit(heads,parents,target):
    torch.set_num_threads(6);dtype=torch.float64
    init=initialize(heads,parents,target)
    active=np.array([j for j in range(len(parents)) if np.any(parents==j)],int)
    leaves=np.array([j for j in range(len(parents)) if not np.any(parents==j)],int)
    init_t=torch.tensor(init,dtype=dtype);h=torch.tensor(heads,dtype=dtype);y=torch.tensor(target,dtype=dtype)
    delta=torch.zeros((len(target),len(active),3),dtype=dtype,requires_grad=True)
    scale=float(np.linalg.norm(np.ptp(heads,axis=0)))
    opt=torch.optim.LBFGS([delta],lr=1.,max_iter=CONFIG['max_iterations'],history_size=CONFIG['history_size'],
                         tolerance_grad=CONFIG['tolerance_grad'],tolerance_change=CONFIG['tolerance_change'],line_search_fn='strong_wolfe')
    history=[]
    def evaluate():
        correction=torch.zeros((len(target),len(parents),3),dtype=dtype).index_copy(1,torch.tensor(active),delta)
        local=axis_angle_to_matrix(correction)@init_t
        p,g=fk(local,h,parents)
        data=((p-y)/scale).square().mean()
        prior=delta.square().mean()
        acceleration=(g[2:]-2*g[1:-1]+g[:-2]).square().mean() if len(target)>2 else torch.tensor(0.,dtype=dtype)
        loss=data+CONFIG['initial_rotation_prior']*prior+CONFIG['rotation_acceleration']*acceleration
        return loss,p,g,local,data,prior,acceleration
    def closure():
        opt.zero_grad();loss,*_=evaluate();loss.backward();history.append(float(loss.detach()));return loss
    st=time.monotonic();opt.step(closure)
    with torch.no_grad():loss,p,g,local,data,prior,acc=evaluate()
    return dict(position=p.numpy(),global_r=g.numpy(),local=local.numpy(),initial_local=init,
                optimizer=dict(seconds=time.monotonic()-st,evaluations=len(history),initial_loss=history[0],final_loss=float(loss),
                    position_term=float(data),prior_term=float(prior),acceleration_term=float(acc),
                    active_joints=active.tolist(),unobserved_leaf_orientations=leaves.tolist()))


def main():
    OUT.mkdir(exist_ok=True)
    rig=load_rig(RIG);source=np.load(BASE/'converted.npz');target=source['world_pose']+rig.heads[0]
    fps=json.loads((BASE/'protocol.json').read_text())['fps']
    inputs=[RIG,BASE/'converted.npz',BASE/'raw_prediction.npz',BASE/'rig_input.npz',BASE/'protocol.json',Path(__file__)]
    protocol=dict(workflow='novel-motion video reconstruction; local kinematic postprocessing',
        hypothesis='Fit physical rig lengths to frozen recovered joint positions to reduce the learned rotation-stage distortion.',
        character='Saved conditioned SkinTokens deckhand',source='Same 64-frame five-second AI fall; no resampling or new prediction',
        services='CPU NumPy/SciPy/Torch optimization only; no GPU inference, remote service or donor animation',
        baseline=str(BASE.relative_to(ROOT)),config=CONFIG,fps=fps,frames=len(target),
        gate='At least 25% lower mean distance to frozen positions, exact bone lengths and valid rotations; inspect all regional regressions and both views before any delivery decision.',
        scope='Agreement to inferred positions is not 3D ground-truth accuracy. Root fixed; no contact or anatomical-angle constraints.',
        priors=['Branch alignment from child vectors','Minimum swing relative to parent for underconstrained single-child twist',
                'Leaf local orientation stays reference identity; not measured','Weak initializer rotation prior and temporal acceleration penalty'],
        budget='One initialization and one joint optimization, 160 LBFGS iterations maximum; independent synthetic FK/export controls; no tuning sweep',
        hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs})
    dump('protocol.json',protocol)
    # Independent synthetic FK uses BVH writer/reader rather than this optimizer's FK.
    rng=np.random.default_rng(42);controls=[]
    for n in range(5):
        local=Rotation.from_rotvec(rng.normal(0,.22,(rig.n_bones,3))).as_matrix()
        if n==0:local[:]=np.eye(3)
        elif n==4:local[0]=Rotation.from_euler('x',90,degrees=True).as_matrix()
        gr=np.empty_like(local)
        for j,p in enumerate(rig.parents):gr[j]=local[j] if p<0 else gr[p]@local[j]
        bv=build_bvh(rig,gr[None],np.zeros((1,rig.n_bones,3)),fps)
        truth,_=bvhlib.forward_kinematics(bv)
        truth=truth[:,[bv.index(name) for name in rig.bone_names]]
        initial=initialize(rig.heads,rig.parents,truth)
        reconstructed,_=fk(torch.tensor(initial),torch.tensor(rig.heads),rig.parents)
        error=float(abs(reconstructed.numpy()-truth).max());assert error<1e-7
        controls.append(dict(pose=n,known_joint_reconstruction_max_error=error,scope='Joint positions only; twist not observable'))
    dump('controls.json',controls)
    result=fit(rig.heads,rig.parents,target)
    p=result['position'];R=result['global_r'];t=p-rig.heads
    np.savez_compressed(OUT/'motion.npz',R=R,t=t,local=result['local'],target=target,position=p,initial_local=result['initial_local'],fps=fps)
    bv=build_bvh(rig,R,t,fps);bvhlib.write(bv,OUT/'diagnostic_root_relative.bvh')
    reread=bvhlib.load(OUT/'diagnostic_root_relative.bvh');bp,br=bvhlib.forward_kinematics(reread)
    order=[reread.index(n) for n in rig.bone_names];roundtrip=float(abs(bp[:,order]-p).max());assert roundtrip<1e-5
    old=source['world_fk']+rig.heads[0]
    err=np.linalg.norm(p-target,axis=-1);old_err=np.linalg.norm(old-target,axis=-1)
    regions=dict(torso_head=[0,9,10,11,16,17],left_arm=[12,13,14,15],right_arm=[18,19,20,21],left_leg=[1,2,3,4],right_leg=[5,6,7,8])
    lengths=np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]],axis=-1)
    observedlength=np.linalg.norm(p[:,1:]-p[:,rig.parents[1:]],axis=-1)
    region_metrics={name:dict(before=float(old_err[:,idx].mean()),after=float(err[:,idx].mean()),
                            worsened=bool(err[:,idx].mean()>old_err[:,idx].mean())) for name,idx in regions.items()}
    joint_metrics={name:dict(before=float(old_err[:,j].mean()),after=float(err[:,j].mean())) for j,name in enumerate(rig.bone_names)}
    metrics=dict(before_mean=float(old_err.mean()),after_mean=float(err.mean()),before_p95=float(np.percentile(old_err,95)),after_p95=float(np.percentile(err,95)),
        relative_improvement=float(1-err.mean()/old_err.mean()),regions=region_metrics,joints=joint_metrics,
        length_max_error=float(abs(observedlength-lengths).max()),rotation_orthogonality_max=float(abs(R.swapaxes(-1,-2)@R-np.eye(3)).max()),
        determinant_min=float(np.linalg.det(R).min()),bvh_roundtrip_max_error=roundtrip,
        root_translation_max=float(abs(p[:,0]-rig.heads[0]).max()),
        per_frame_before=old_err.mean(1).tolist(),per_frame_after=err.mean(1).tolist(),
        numeric_gate=bool(err.mean()<=.75*old_err.mean()),optimizer=result['optimizer'],
        limitation='All fit errors are against model-inferred positions, not ground truth or pixel observations.')
    dump('metrics.json',metrics)
    print(json.dumps({k:v for k,v in metrics.items() if k not in ['joints','regions','per_frame_before','per_frame_after']},indent=2))


def export_saved_directions():
    """Inspect the saved initializer after shortened targets undermine endpoint fitting."""
    rig=load_rig(RIG);z=np.load(OUT/'motion.npz');directory=OUT/'direction_candidate';directory.mkdir(exist_ok=True)
    p,R=fk(torch.tensor(z['initial_local']),torch.tensor(rig.heads),rig.parents);p=p.numpy();R=R.numpy()
    np.savez_compressed(directory/'motion.npz',position=p,R=R,t=p-rig.heads,local=z['initial_local'],target=z['target'],fps=z['fps'])
    bvhlib.write(build_bvh(rig,R,p-rig.heads,float(z['fps'])),directory/'diagnostic_root_relative.bvh')
    bv=bvhlib.load(directory/'diagnostic_root_relative.bvh');bp,_=bvhlib.forward_kinematics(bv)
    error=float(abs(bp[:,[bv.index(n) for n in rig.bone_names]]-p).max());assert error<1e-5
    result=dict(mean_distance_to_inferred_positions=float(np.linalg.norm(p-z['target'],axis=-1).mean()),
                bvh_roundtrip_max_error=error,note='Saved direction-based initialization from the same bounded fit; no additional optimization or inference. Visual quality remains unapproved.')
    (directory/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',nargs='?',choices=['fit','directions'],default='fit')
    export_saved_directions() if parser.parse_args().stage=='directions' else main()
