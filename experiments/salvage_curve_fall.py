"""Bounded continuous-pose and body-support trial on the frozen Salvage fall.

No GPU inference, rig changes or modification of the previous experiment.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation, Slerp
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic import bvh
from animagic.stages.fit import build_bvh
from experiments import salvage_landmark_fall as old

OUT=ROOT/'experiments/out/salvage_curve_fall'
PREVIOUS=old.OUT
KNOWN=ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz'
INTERIOR=[12,24,36,45,50,56,62,68,74,82]


def basis(times, end=90):
    """Cubic curve; final three controls tied for zero velocity/acceleration.

    Evaluating beyond the observed terminal hold returns the same endpoint.
    This is an action-specific ending assumption, not a universal cutoff.
    """
    knots=np.r_[[0]*4,INTERIOR,[end]*4].astype(float)
    dense=BSpline.design_matrix(np.minimum(times,end),knots,3).toarray()
    return np.c_[dense[:,:-3],dense[:,-3:].sum(1)]


def six_to_matrix(six):
    x=torch.nn.functional.normalize(six[...,:3],dim=-1,eps=1e-9)
    y0=six[...,3:];y=torch.nn.functional.normalize(y0-(x*y0).sum(-1,keepdim=True)*x,dim=-1,eps=1e-9)
    return torch.stack([x,y,torch.linalg.cross(x,y,dim=-1)],dim=-1)


def matrix_to_six(matrix):
    return np.swapaxes(matrix[...,:2],-1,-2).reshape(*matrix.shape[:-2],6)


class Curve(torch.nn.Module):
    def __init__(self, local, root):
        super().__init__()
        B=basis(np.arange(len(local)))
        six=matrix_to_six(local)
        self.rot=torch.nn.Parameter(torch.tensor(np.linalg.lstsq(B,six.reshape(len(local),-1),rcond=None)[0].reshape(B.shape[1],local.shape[1],6)))
        self.root=torch.nn.Parameter(torch.tensor(np.linalg.lstsq(B,root,rcond=None)[0]))
        self.register_buffer('B',torch.tensor(B))

    def forward(self,times=None):
        B=self.B if times is None else torch.tensor(basis(np.asarray(times)),dtype=self.rot.dtype)
        return six_to_matrix(torch.einsum('tk,kjc->tjc',B,self.rot)),B@self.root


class Model(old.Model):
    def __init__(self,rig,cam):
        super().__init__(rig,cam)
        v=rig.verts_arm
        # Front central overalls patch; geometry is known, its support is inferred.
        belly=np.flatnonzero((abs(v[:,0])<.075)&(v[:,1]<-.145)&(v[:,2]>.27)&(v[:,2]<.46))
        assert len(belly)>=8
        self.belly_vertices=belly
        self.selected=np.unique(np.r_[self.selected,belly])
        coeff=rig.weights[:,:,None]*(v[:,None,:]-rig.heads[None,:,:])
        self.sample_coeff=torch.tensor(coeff[self.selected]);self.sample_weights=torch.tensor(rig.weights[self.selected])
        dom=rig.weights.argmax(1)
        self.contact_ids={name:np.flatnonzero(np.isin(dom[self.selected],bs))for name,bs in
                          [('L_palm',[15]),('R_palm',[21]),('L_foot',[3,4]),('R_foot',[7,8])]}
        self.belly_ids=np.flatnonzero(np.isin(self.selected,belly))


def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    for path,h in p['hashes'].items():assert old.digest(ROOT/path)==h,path
    return p


def prepare():
    OUT.mkdir(exist_ok=False)
    rig,cam,_,_=old.read_inputs();m=Model(rig,cam)
    for name in ['annotations.json','contacts.json','surface_regions.json']:
        shutil.copy2(PREVIOUS/name,OUT/name)
    old.save(OUT/'body_support.json',dict(belly_vertex_ids=m.belly_vertices.tolist(),
        interval=[56,119],settled_from=90,floor_z=float(rig.verts_arm[:,2].min()),
        evidence='Agent source review: front of overalls rests on the ground after impact; source is settled by frame 90.',
        assumptions='Front-central rest-mesh patch approximates belly support. Waist front normal points mostly downward while supported. No new measured 3D orientation or hidden-leg labels.',
        patch_selection='abs(x)<.075, y<-.145, .27<z<.46 in frozen rest armature space',
        constraints='Belly minimum surface height near floor; waist front dot world-down >= .65 as soft prior. Final three spline controls tied from source frame 90 onward.'))
    paths=[old.RIG,old.GLB,old.SOURCE,old.CAMERA,old.BASE,KNOWN,Path(__file__),Path(old.__file__),
           PREVIOUS/'candidate.npz',PREVIOUS/'metrics.json',OUT/'annotations.json',OUT/'contacts.json',OUT/'body_support.json']
    old.save(OUT/'protocol.json',dict(path='novel-motion video reconstruction',
        hypothesis='Absolute continuous pose/root curves and supported torso geometry reduce between-label excursions without new inference or skin changes.',
        hashes={str(p.relative_to(ROOT)):old.digest(p)for p in paths},
        curve=dict(degree=3,interior_knots_source_frames=INTERIOR,end=90,tied_final_controls=3,representation='6D rotation columns normalized to SO(3); absolute curves, not correction atop jittery per-frame poses'),
        budget='One fixed known-articulation reconstruction and one actual fall fit. 400 Adam steps plus at most 120 LBFGS iterations per case. No sweeps.',
        optimizer=dict(adam_steps=400,adam_lr=.02,lbfgs_iterations=120,lbfgs_evaluations=160),
        weights=dict(observation=1.,rotation_prior=.04,depth_prior=.04,root_depth_prior=.04,
                     position_acceleration=.03,rotation_acceleration=.015,contact_height=2.,contact_velocity=.15,
                     floor=.4,joint_bend=.1,belly_height=1.,belly_normal=.15),
        frozen_evaluation='Same 88 fit and 41 held-out pixel labels. Compare mean/median/max and every region/frame against raw and previous fit. Final hold is imposed from checked source, not independently inferred.',
        candidate_criteria='Held-out mean and maximum improve over previous fit; impact held-out median does not worsen; no final-hold excursion; full-mesh support, acceleration, deformation and both-view review remain separate.',
        control='Sequence from six saved authored poses with quintic time-eased SLERP, plus deterministic smooth rotation/root perturbations. Same sparse label names/frames. Assess complete known 3D and hidden limbs. No fall contact semantics imposed on different control motion.',
        technical_gates='Basis partition of unity, constant final pose and endpoint derivatives, proper rotations, fixed lengths, finite gradients and correct export. Known 3D recovery is separately reported and cannot confer generalization.',
        services='Local CPU float64 and Blender only; saved GPU predictions and SkinTokens rig reused.',
        limitations=['Camera applicability and source anatomy remain uncertain.','No observed hidden leg depth.','No independent truth for actual fall.','Bundle trial cannot isolate curves versus support versus optimizer.']))
    (OUT/'workflow-review.md').write_text('Novel-motion Salvage natural fall. Frozen rig/source/predictions and previous rejected fit; see protocol.json for hashes. One continuous-curve/body-support bundle. Skeleton, deformation, ending and delivery: needs_review until recorded validation.\n')
    print('Frozen curve/support protocol; belly vertices',len(m.belly_vertices),flush=True)


def optimize(m,prior_local,prior_root,rows,support,tag):
    protocol=verify();w=protocol['weights'];settings=protocol['optimizer']
    curve=Curve(prior_local,prior_root)
    fixed=torch.tensor(prior_local);root_base=torch.tensor(prior_root)
    G0,P0,_,_=m.evaluate(fixed,root_base)
    relative_depth0=((P0-P0[:,:1])@m.camR.T)[...,2]
    fi=torch.tensor([r['frame']for r in rows]);ji=torch.tensor([m.point_names.index(r['point'])for r in rows])
    target=torch.tensor([r['uv']for r in rows],dtype=torch.float64)
    sigma=torch.tensor([r['sigma_px']for r in rows],dtype=torch.float64)
    contacts=json.loads((OUT/'contacts.json').read_text());body=json.loads((OUT/'body_support.json').read_text())
    floor=contacts['floor_z'];start=time.monotonic();history=[];calls=0
    def loss_terms():
        local,root=curve();G,P,points,samples=m.evaluate(local,root)
        residual=(m.project(points)[fi,ji]-target)/sigma[:,None]
        terms=dict(observation=(torch.sqrt(1+residual.square())-1).mean(),
                   rotation_prior=(local-fixed).square().mean(),
                   depth_prior=(((((P-P[:,:1])@m.camR.T)[...,2])-relative_depth0)/.15).square().mean(),
                   root_depth_prior=(((root-root_base)@m.camR.T)[:,2]/.2).square().mean(),
                   position_acceleration=(torch.diff(P,n=2,dim=0)*24**2/10).square().mean(),
                   rotation_acceleration=(torch.diff(G,n=2,dim=0)*24**2/20).square().mean())
        if support:
            terms['floor']=(torch.relu(floor-samples[...,2]).topk(max(1,len(m.selected)//20),dim=1).values/.01).square().mean()
            heights=[];vel=[]
            for c in contacts['intervals']:
                part=samples[c['start']:c['end']+1,m.contact_ids[c['region']]]
                heights.append(((part[...,2].min(1).values-floor)/.015).square().mean())
                vel.append((torch.diff(part,dim=0)[...,:2]*24/.15).square().mean())
            terms['contact_height']=torch.stack(heights).mean();terms['contact_velocity']=torch.stack(vel).mean()
            a,b=body['interval'];patch=samples[a:b+1,m.belly_ids]
            terms['belly_height']=((patch[...,2].min(1).values-floor)/.025).square().mean()
            # G @ rest front (0,-1,0); dot with world down is G[z,y].
            terms['belly_normal']=torch.relu(.65-G[a:b+1,9,2,1]).square().mean()
        angles=[]
        for a,b,c in [(1,2,3),(5,6,7),(13,14,15),(19,20,21)]:
            u=torch.nn.functional.normalize(P[:,b]-P[:,a],dim=-1);v=torch.nn.functional.normalize(P[:,c]-P[:,b],dim=-1)
            angles.append(torch.relu(-.9063-(u*v).sum(-1)).square().mean())
        terms['joint_bend']=torch.stack(angles).mean()
        return sum(w[k]*v for k,v in terms.items()),terms
    optimizer=torch.optim.Adam(curve.parameters(),lr=settings['adam_lr'])
    for step in range(settings['adam_steps']):
        optimizer.zero_grad();loss,terms=loss_terms();assert torch.isfinite(loss);loss.backward();optimizer.step()
        if step%100==0:
            row=dict(stage='adam',step=step,loss=float(loss.detach()),elapsed=time.monotonic()-start)
            history.append(row);print(tag,json.dumps(row),flush=True)
    optimizer=torch.optim.LBFGS(curve.parameters(),lr=.8,max_iter=settings['lbfgs_iterations'],max_eval=settings['lbfgs_evaluations'],line_search_fn='strong_wolfe',tolerance_change=1e-10)
    def closure():
        nonlocal calls
        optimizer.zero_grad();loss,terms=loss_terms();assert torch.isfinite(loss);loss.backward();calls+=1;return loss
    optimizer.step(closure)
    loss,terms=loss_terms()
    history.append(dict(stage='final',loss=float(loss.detach()),terms={k:float(v.detach())for k,v in terms.items()},elapsed=time.monotonic()-start,lbfgs_evaluations=calls))
    old.save(OUT/(tag+'_optimization.json'),dict(history=history,seconds=time.monotonic()-start,protocol_sha256=old.digest(OUT/'protocol.json')))
    return curve


def output(m,curve,name):
    with torch.no_grad():
        local,root=curve();G,P,points,samples=m.evaluate(local,root)
    np.savez_compressed(OUT/(name+'.npz'),local=local.numpy(),R=G.numpy(),position=P.numpy(),t=P.numpy()-m.rig.heads,
                        points=points.numpy(),fps=24,frame_indices=np.arange(120),rotation_coefficients=curve.rot.detach().numpy(),root_coefficients=curve.root.detach().numpy())
    bvh.write(build_bvh(m.rig,G.numpy(),P.numpy()-m.rig.heads,24),OUT/(name+'.bvh'))
    return G.numpy(),P.numpy(),points.numpy()


def controls():
    assert not (OUT/'known_result.npz').exists();verify();torch.set_num_threads(2);torch.manual_seed(7)
    rig,cam,_,_=old.read_inputs();m=Model(rig,cam);z=np.load(KNOWN)
    # Independent trajectory construction: quintic-eased SLERP between authored
    # poses, not generated by the fitted B-spline parameterization.
    keys=[0,15,30,45,53,68,90];which=[1,3,1,4,5,4,5]
    truth=np.empty((120,22,3,3))
    for t in range(120):
        k=min(max(np.searchsorted(keys,t,side='right')-1,0),len(keys)-2)
        u=np.clip((t-keys[k])/(keys[k+1]-keys[k]),0,1);u=u**3*(10-15*u+6*u*u)
        for j in range(22):truth[t,j]=Slerp([0,1],Rotation.from_matrix(z['local'][[which[k],which[k+1]],j]))([u]).as_matrix()[0]
    root=np.tile(rig.heads[0],(120,1));phase=np.minimum(np.arange(120),90)/90
    root[:,1]+=.08*phase;root[:,2]+=.035*np.sin(np.pi*phase)**2
    with torch.no_grad():G,P,points,_=m.evaluate(torch.tensor(truth),torch.tensor(root))
    rng=np.random.default_rng(47);angles=rng.normal(size=(22,3))*.12
    envelope=(.65+.35*np.sin(phase*np.pi))[:,None,None]
    noise=Rotation.from_rotvec((angles[None]*envelope).reshape(-1,3)).as_matrix().reshape(120,22,3,3)
    prior=noise@truth;prior_root=root+np.array([.015,-.04,.025])
    rows=json.loads((OUT/'annotations.json').read_text())['labels']
    uv=m.project(points).numpy()
    exact=[dict(r,uv=uv[r['frame'],m.point_names.index(r['point'])].tolist())for r in rows]
    old.save(OUT/'known_observations.json',dict(labels=exact,scope='Exact projections from authored control sequence; identical sparse visibility mask.'))
    np.savez_compressed(OUT/'known_truth.npz',local=truth,R=G.numpy(),position=P.numpy(),points=points.numpy(),root=root,prior_local=prior,prior_root=prior_root)
    curve=optimize(m,prior,prior_root,[r for r in exact if r['split']=='fit'],False,'known')
    ng,np_,npoints=output(m,curve,'known_result')
    with torch.no_grad():pg,pp,ppoints,_=m.evaluate(torch.tensor(prior),torch.tensor(prior_root))
    metrics={}
    for label,pos,pts in [('prior',pp.numpy(),ppoints.numpy()),('curve',np_,npoints)]:
        err=np.linalg.norm(pos-P.numpy(),axis=-1);projected=cam.project(pts.reshape(-1,3)).reshape(120,-1,2)
        hold=[np.linalg.norm(projected[r['frame'],m.point_names.index(r['point'])]-r['uv'])for r in exact if r['split']=='heldout']
        metrics[label]=dict(joint_mean=float(err.mean()),joint_max=float(err.max()),hidden_leg_mean=float(err[:,[5,6,7,8]].mean()),heldout_pixel_mean=float(np.mean(hold)),heldout_pixel_max=float(np.max(hold)))
    B=basis(np.linspace(0,119,477));assert abs(B.sum(1)-1).max()<1e-12
    with torch.no_grad():local,rt=curve(np.array([89.998,89.999,90,90.001,119]))
    endpoint_step=float((local[2:]-local[2]).abs().max());assert endpoint_step<1e-12 and (rt[2:]-rt[2]).abs().max()<1e-12
    assert np.linalg.det(ng).min()>.99999
    eps=1e-3;derivative=float(np.max(abs((basis(np.array([90]))-basis(np.array([90-eps])))/eps)))
    assert derivative<1e-6
    metrics['technical_controls']=dict(partition_error=float(abs(B.sum(1)-1).max()),endpoint_rotation_step=endpoint_step,endpoint_basis_derivative=derivative,proper_rotations=True)
    metrics['recovery_improved']=bool(metrics['curve']['joint_mean']<metrics['prior']['joint_mean'] and metrics['curve']['heldout_pixel_mean']<metrics['prior']['heldout_pixel_mean'])
    metrics['scope']='Known articulation sequence, sparse exact observations, perturbed prior; no physical-fall or skin qualification. Contact semantics disabled for this different control sequence.'
    old.save(OUT/'known_metrics.json',metrics);print(json.dumps(metrics,indent=2),flush=True)


def fit():
    assert not (OUT/'candidate.npz').exists();verify();assert (OUT/'known_metrics.json').exists()
    torch.set_num_threads(2);rig,cam,local,root=old.read_inputs();m=Model(rig,cam)
    rows=[r for r in json.loads((OUT/'annotations.json').read_text())['labels']if r['split']=='fit']
    curve=optimize(m,local,root,rows,True,'fall');output(m,curve,'candidate')
    # Evaluation compares previous rejected landmark fit to new candidate. The
    # original raw decode remains independently available with its saved metrics.
    for suffix in ['.npz','.bvh']:
        shutil.copy2(PREVIOUS/('candidate'+suffix),OUT/('baseline'+suffix))
    # Actual continuous evaluation at quarter-frame times, before export.
    times=np.arange(477)/4
    with torch.no_grad():
        L,r=curve(times);G,P,points,samples=m.evaluate(L,r)
    lengths=(P[:,1:]-P[:,rig.parents[1:]]).norm(dim=-1).numpy()
    rest=np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]],axis=-1)
    np.savez_compressed(OUT/'subframes.npz',R=G.numpy(),position=P.numpy(),times=times,fps=96)
    old.save(OUT/'curve_validation.json',dict(frames=120,fps=24,subframes=477,subframe_fps=96,
        bone_length_max_error=float(abs(lengths-rest).max()),rotation_determinant_min=float(torch.linalg.det(G).min()),
        held_pose_max_step=float((P[times>=90]-P[times>=90][0]).abs().max()),
        sampled_surface_penetration_max=float(torch.relu(-samples[...,2]).max()),
        scope='Direct continuous-curve evaluation; exported subframe interpolation is a separate check.'))


def review():
    verify()
    # Reuse identical measurement definitions without altering old files.
    old.OUT=OUT
    old.review()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','controls','fit','review'])
    globals()[p.parse_args().stage]()
