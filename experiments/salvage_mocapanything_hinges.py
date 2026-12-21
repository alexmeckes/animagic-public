"""One saved-video anatomy/depth trial; no learned inference or skin changes."""
from pathlib import Path
import sys, json, time
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.salvage_mocapanything_kinematic import fk, sha, BASE, RIG
from animagic.rig import load_rig
from animagic.stages.ik import axis_angle_to_matrix
from animagic.stages.fit import build_bvh
from animagic import bvh as bvhlib

OUT = ROOT/'experiments/out/salvage_mocapanything_hinges'
BEFORE = ROOT/'experiments/out/salvage_mocapanything_kinematic/direction_candidate/motion.npz'
CONFIG = dict(direction=1., position=.1, camera_depth=.1, initializer_prior=.003,
              rotation_acceleration=.01, max_iterations=160)
CHAINS = [(1,2,3), (5,6,7), (13,14,15), (19,20,21)]


def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2)+'\n')


def anatomy(rig):
    """Axes expressed in rest armature coordinates, transported by the parent.

    This rig stores local delta rotations in common rest axes, not bone-tail axes.
    Knee flexion moves an ankle backward (+Y), elbow flexion a hand forward (-Y).
    Small noncollinearity in the quantized rest skeleton is retained.
    """
    axes=[]
    for a,b,c in CHAINS:
        distal=rig.heads[c]-rig.heads[b]
        desired=np.array([0., 1. if 'Calf' in rig.bone_names[b] else -1., 0.])
        axis=np.cross(distal, desired); axis/=np.linalg.norm(axis); axes.append(axis)
    return np.array(axes), np.deg2rad([145.,145.,150.,150.])


def controls(rig, axes, limits):
    poses=[]; labels=[]; checks=[]
    for k,(a,b,c) in enumerate(CHAINS):
        for degrees in [0.,90.,float(np.rad2deg(limits[k]))]:
            for tilted in [False,True]:
                local=np.tile(np.eye(3),(rig.n_bones,1,1))
                local[b]=Rotation.from_rotvec(axes[k]*np.deg2rad(degrees)).as_matrix()
                root=Rotation.from_euler('x',90,degrees=True).as_matrix() if tilted else np.eye(3)
                local[0]=root
                p,g=fk(torch.tensor(local[None]),torch.tensor(rig.heads),rig.parents)
                p=p.numpy()[0];g=g.numpy()[0]
                # Independent scalar Rodrigues reference, not FK's rotation implementation.
                v=rig.heads[c]-rig.heads[b]; angle=np.deg2rad(degrees); axis=axes[k]
                rotated=v*np.cos(angle)+np.cross(axis,v)*np.sin(angle)+axis*(axis@v)*(1-np.cos(angle))
                expected=root@(rig.heads[b]-rig.heads[0]+rotated)+rig.heads[0]
                error=float(abs(p[c]-expected).max()); assert error<1e-10
                if degrees==90:
                    # Sign checked in the anatomical body frame even after a 90-degree fall.
                    rel=root.T@(p[c]-p[b]); sign=1 if k<2 else -1
                    assert sign*rel[1] > .9*np.linalg.norm(v)
                bv=build_bvh(rig,g[None],(p-rig.heads)[None],12.8)
                bp,_=bvhlib.forward_kinematics(bv)
                be=float(abs(bp[0,[bv.index(n) for n in rig.bone_names]]-p).max()); assert be<1e-7
                labels.append(f'{rig.bone_names[b]} {degrees:.0f} deg / '+('fallen' if tilted else 'upright'))
                poses.append(p);checks.append(dict(label=labels[-1],analytic_error=error,bvh_error=be))
    np.savez_compressed(OUT/'controls.npz',position=poses,labels=labels)
    dump('controls.json',dict(status='passed',checks=checks,
        scope='Analytic bend sign, parent-frame transport and independent BVH FK on actual rig. No skin or recovered-motion validation.'))


def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise RuntimeError('Preserve existing trial; use a new explicit output directory for another fit')
    rig=load_rig(RIG);axes,limits=anatomy(rig)
    inputs=[RIG,BEFORE,BASE/'converted.npz',BASE/'rig_input.npz',Path(__file__),
            ROOT/'experiments/salvage_mocapanything_kinematic.py',
            ROOT/'experiments/out/salvage_goofy_fall/reference.mp4']
    dump('protocol.json',dict(workflow='Novel-motion video reconstruction / saved-position postprocessing',
        hypothesis='Hard anatomical hinge axes and bounds, length-independent segment directions, and weaker camera-depth evidence reduce limb folding.',
        config=CONFIG,budget='One CPU LBFGS fit, max 160 iterations, after known-pose checks; no parameter sweep',
        baseline=str(BEFORE.relative_to(ROOT)),character='Same conditioned SkinTokens Salvage deckhand',
        services='CPU Torch/NumPy/SciPy only; no video generation, GPU inference or skin changes',
        timing='64 frames at 12.8 FPS, same five-second one-shot fall; root fixed',
        hinges={rig.bone_names[b]:dict(axis=axes[k].tolist(),limits_deg=[0,float(np.rad2deg(limits[k]))]) for k,(a,b,c) in enumerate(CHAINS)},
        metrics='Exact lengths, proper rotations, anatomical bounds, BVH roundtrip; all regional camera XY and 3D residuals, temporal acceleration and phase frames. No fidelity threshold can approve visual motion.',
        observed=['Exact saved rig heads, hierarchy and source frames; previous length inconsistency'],
        inferred=['All target joints including camera-plane components are model predictions, not measured pixels',
                  'Forward -Y, up +Z; character-specific hinge axes/bounds',
                  'Minimum-twist baseline for ball joints; identity local leaf orientations',
                  'Depth weight 0.1 is a declared prior, not calibrated uncertainty'],
        unknown=['True hidden-side depth/twist, root travel, floor/contact, hand orientation, skin quality'],
        hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs}))
    controls(rig,axes,limits)


def fit():
    protocol=json.loads((OUT/'protocol.json').read_text())
    if protocol['config']!=CONFIG: raise RuntimeError('Frozen config changed')
    for path,digest in protocol['hashes'].items():
        assert sha(ROOT/path)==digest, path
    assert not (OUT/'motion.npz').exists(), 'Refusing to overwrite a fitted trial'
    rig=load_rig(RIG);old=np.load(BEFORE);y=old['target'];init=old['local']
    axes,limits=anatomy(rig);hinges=[b for a,b,c in CHAINS]
    active=[j for j in range(rig.n_bones) if np.any(rig.parents==j) and j not in hinges]
    # Closest allowed rotation for each hinge; shoulder/hip twist remains a declared prior.
    rv=Rotation.from_matrix(init[:,hinges].reshape(-1,3,3)).as_rotvec().reshape(len(y),4,3)
    angle=np.clip((rv*axes).sum(-1),.01,limits-.01)
    torch.set_num_threads(6);dtype=torch.float64
    tensor=lambda a:torch.tensor(a,dtype=dtype)
    delta=torch.zeros((len(y),len(active),3),dtype=dtype,requires_grad=True)
    logits=tensor(np.log(angle/(limits-angle))).requires_grad_()
    h=tensor(rig.heads);yt=tensor(y);it=tensor(init);at=tensor(axes);lt=tensor(limits)
    A=tensor(np.load(BASE/'rig_input.npz')['A']);weight=tensor([1.,1.,CONFIG['camera_depth']])
    edges=np.arange(1,rig.n_bones);parents=rig.parents[1:]
    unit=lambda x:x/x.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    targetdir=unit(yt[:,edges]-yt[:,parents]);scale=float(np.linalg.norm(np.ptp(rig.heads,axis=0)))
    def evaluate():
        angle=lt*torch.sigmoid(logits)
        ball=axis_angle_to_matrix(delta)@it[:,active]
        local=it.clone().index_copy(1,torch.tensor(active),ball)
        local=local.index_copy(1,torch.tensor(hinges),axis_angle_to_matrix(angle[...,None]*at))
        p,g=fk(local,h,rig.parents)
        direction=((unit(p[:,edges]-p[:,parents])-targetdir)@A.T).square().mul(weight).mean()
        position=(((p-yt)/scale)@A.T).square().mul(weight).mean()
        prior=delta.square().mean()
        acceleration=(g[2:]-2*g[1:-1]+g[:-2]).square().mean()
        loss=CONFIG['direction']*direction+CONFIG['position']*position+CONFIG['initializer_prior']*prior+CONFIG['rotation_acceleration']*acceleration
        return loss,p,g,local,angle,dict(direction=direction,position=position,prior=prior,acceleration=acceleration)
    history=[]
    opt=torch.optim.LBFGS([delta,logits],max_iter=CONFIG['max_iterations'],history_size=30,
                         tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss,*_=evaluate();loss.backward();history.append(float(loss.detach()));return loss
    start=time.monotonic();opt.step(closure);seconds=time.monotonic()-start
    with torch.no_grad():loss,p,g,local,angles,terms=evaluate()
    p=p.numpy();g=g.numpy();local=local.numpy();angles=angles.numpy()
    np.savez_compressed(OUT/'motion.npz',position=p,R=g,t=p-rig.heads,local=local,target=y,fps=old['fps'],hinge_angles=angles)
    bvhlib.write(build_bvh(rig,g,p-rig.heads,float(old['fps'])),OUT/'diagnostic_root_relative.bvh')
    bv=bvhlib.load(OUT/'diagnostic_root_relative.bvh');bp,_=bvhlib.forward_kinematics(bv)
    roundtrip=float(abs(bp[:,[bv.index(n) for n in rig.bone_names]]-p).max())
    before=old['position'];regions=dict(all=list(range(rig.n_bones)),torso_head=[0,9,10,11,16,17],left_arm=[12,13,14,15],right_arm=[18,19,20,21],left_leg=[1,2,3,4],right_leg=[5,6,7,8])
    def report(pos):
        res=(pos-y)@A.numpy().T
        return {name:dict(distance_3d=float(np.linalg.norm(res[:,ids],axis=-1).mean()),
                          distance_camera_xy=float(np.linalg.norm(res[:,ids,:2],axis=-1).mean()),
                          distance_depth=float(abs(res[:,ids,2]).mean()),
                          distance_p95=float(np.percentile(np.linalg.norm(res[:,ids],axis=-1),95))) for name,ids in regions.items()}
    beforemetrics=report(before);aftermetrics=report(p)
    lengtherror=float(abs(np.linalg.norm(p[:,edges]-p[:,parents],axis=-1)-np.linalg.norm(rig.heads[edges]-rig.heads[parents],axis=-1)).max())
    ortho=float(abs(g.swapaxes(-1,-2)@g-np.eye(3)).max())
    assert lengtherror<1e-8 and ortho<1e-8 and roundtrip<1e-5 and np.linalg.det(g).min()>.999999
    assert (angles>=0).all() and (angles<=limits).all()
    # Off-axis energy of old local hinge rotations quantifies the removed freedom,
    # not the correctness of the world-space bend plane.
    offaxis=np.linalg.norm(rv-(rv*axes).sum(-1)[...,None]*axes,axis=-1)
    metrics=dict(before=beforemetrics,after=aftermetrics,
        hinge_degrees={rig.bone_names[b]:dict(min=float(np.rad2deg(angles[:,k]).min()),max=float(np.rad2deg(angles[:,k]).max()),
            previous_off_axis_median=float(np.median(np.rad2deg(offaxis[:,k])))) for k,b in enumerate(hinges)},
        regional_camera_xy_regressions=[name for name in regions if aftermetrics[name]['distance_camera_xy']>beforemetrics[name]['distance_camera_xy']],
        length_max_error=lengtherror,rotation_orthogonality_max=ortho,bvh_roundtrip_max_error=roundtrip,
        joint_acceleration_before=float(np.linalg.norm(np.diff(before,n=2,axis=0)*float(old['fps'])**2,axis=-1).mean()),
        joint_acceleration_after=float(np.linalg.norm(np.diff(p,n=2,axis=0)*float(old['fps'])**2,axis=-1).mean()),
        optimizer=dict(seconds=seconds,evaluations=len(history),initial_loss=history[0],final_loss=float(loss),terms={k:float(v) for k,v in terms.items()}),
        technical_status='passed',limitation='Residuals compare model estimates, not measured pixels or ground truth. Hinge compliance cannot verify shoulder/hip twist or contacts.')
    dump('metrics.json',metrics);print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','fit'])
    prepare() if parser.parse_args().stage=='prepare' else fit()
