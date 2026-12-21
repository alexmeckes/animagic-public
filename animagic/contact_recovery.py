"""Optional bounded root/pose recovery from explicit image and support evidence.

Runs after root-relative inference. It never changes skin, invents observations,
or approves an animation. Source phases/regions are supplied assumptions.
"""
from __future__ import annotations
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation, Slerp
from pydantic import Field, model_validator

from .measurements import Strict, PinnedFile, digest
from .camera import PinholeCamera


class PointObservation(Strict):
    frame: int = Field(ge=0)
    point: str
    uv: tuple[float, float]
    sigma_px: float = Field(gt=0)
    split: str


class Support(Strict):
    region: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    tolerance: float = Field(gt=0)
    stationary: bool = False
    flat: bool = False  # broadside surface support, explicitly selected by action profile


class RecoveryProfile(Strict):
    version: int = 1
    rig_sha256: str
    source: PinnedFile
    camera: PinnedFile
    camera_view: str
    fps: float = Field(gt=0)
    frames: int = Field(ge=4)
    settled_from: int | None = None
    regions: dict[str, list[int]]  # named rest vertex identities, not face labels
    observations: list[PointObservation]
    supports: list[Support]
    floor_z: float
    joint_limits_deg: dict[str, float]  # bounds on correction, not anatomical limits
    knot_spacing_seconds: float = Field(default=.25, gt=0)
    adam_steps: int = Field(default=300, ge=0, le=1000)
    lbfgs_steps: int = Field(default=80, ge=0, le=200)
    assumptions: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_evidence(self):
        if self.version != 1 or not self.observations or not self.supports:
            raise ValueError('Version1 profile needs image and support evidence')
        if self.settled_from is not None and not 2 <= self.settled_from < self.frames:
            raise ValueError('Invalid settled interval')
        for o in self.observations:
            if o.frame >= self.frames or o.split not in ('fit','heldout'):
                raise ValueError('Invalid observation time/split')
        if len({(o.frame,o.point) for o in self.observations}) != len(self.observations):
            raise ValueError('Duplicate observation')
        for s in self.supports:
            if s.region not in self.regions or not 0 <= s.start <= s.end < self.frames:
                raise ValueError('Invalid support region/interval')
        for ids in self.regions.values():
            if not ids or len(set(ids)) != len(ids) or min(ids)<0:
                raise ValueError('Invalid surface region')
        if any(not 0 < x <= 90 for x in self.joint_limits_deg.values()):
            raise ValueError('Correction limits must be in (0,90] degrees')
        return self


def read_profile(path, rig, rig_path, source=None):
    path=Path(path).resolve();p=RecoveryProfile.model_validate_json(path.read_text())
    if digest(rig_path)!=p.rig_sha256:raise ValueError('Recovery rig hash mismatch')
    for ref in (p.source,p.camera):
        ref.path=(path.parent/ref.path).resolve()
        if digest(ref.path)!=ref.sha256:raise ValueError(f'Recovery evidence changed: {ref.path}')
    if source and digest(source)!=p.source.sha256:raise ValueError('Recovery source mismatch')
    if max(max(x) for x in p.regions.values())>=len(rig.verts_world):raise ValueError('Region outside rig')
    if not set(p.joint_limits_deg)<=set(rig.bone_names):raise ValueError('Unknown correction joint')
    if not all(o.point in p.regions or o.point in rig.bone_names for o in p.observations):raise ValueError('Unknown observed point')
    if not np.allclose(rig.arm_world,np.eye(4),atol=1e-7):raise ValueError('Recovery currently requires world-aligned rig coordinates')
    return p


def resample_prior(rig, motion, profile):
    z=np.load(motion);G=z['R'];L=G.copy()
    for j,p in enumerate(rig.parents):
        if p>=0:L[:,j]=G[:,p].swapaxes(-1,-2)@G[:,j]
    source=np.arange(len(G))/float(z['fps']);target=np.minimum(np.arange(profile.frames)/profile.fps,source[-1])
    local=np.stack([Slerp(source,Rotation.from_matrix(L[:,j]))(target).as_matrix() for j in range(rig.n_bones)],1)
    root=np.stack([np.interp(target,source,z['position'][:,0,k]) for k in range(3)],1)
    if profile.settled_from is not None:
        local[profile.settled_from:]=local[profile.settled_from]
        root[profile.settled_from:]=root[profile.settled_from]
    return local,root


def correction_basis(profile):
    end=(profile.settled_from if profile.settled_from is not None else profile.frames-1)/profile.fps
    knots=np.r_[[0]*4,np.arange(profile.knot_spacing_seconds,end,profile.knot_spacing_seconds),[end]*4]
    times=np.minimum(np.arange(profile.frames)/profile.fps,end)
    B=BSpline.design_matrix(times,knots,3).toarray()
    if profile.settled_from is not None:
        B=np.c_[B[:,:-3],B[:,-3:].sum(1)]
    return B


class Model:
    def __init__(self,rig,profile):
        import torch
        self.torch=torch;self.rig=rig;self.profile=profile
        self.camera=PinholeCamera.from_blender(json.loads(profile.camera.path.read_text())['cameras'][profile.camera_view])
        self.heads=torch.tensor(rig.heads,dtype=torch.float64)
        cf=rig.weights[:,:,None]*(rig.verts_arm[:,None]-rig.heads[None])
        self.cf=torch.tensor(cf,dtype=torch.float64);self.w=torch.tensor(rig.weights,dtype=torch.float64)
        self.point_names=rig.bone_names+list(profile.regions)
        self.pc=torch.tensor(np.stack([cf[x].mean(0) for x in profile.regions.values()]),dtype=torch.float64)
        self.pw=torch.tensor(np.stack([rig.weights[x].mean(0) for x in profile.regions.values()]),dtype=torch.float64)
        self.camR=torch.tensor(self.camera.R_wc);self.camt=torch.tensor(self.camera.t_wc)
        self.flat_widths={}
        for support in profile.supports:
            if support.flat:
                v=rig.verts_arm[profile.regions[support.region]]
                if len(v)<4:raise ValueError('Flat support needs a surface region')
                _,sv,axes=np.linalg.svd(v-v.mean(0),full_matrices=False)
                if sv[-1]>.65*sv[0]:raise ValueError('Flat support region has no well-defined thin axis')
                h=v@axes[-1]
                self.flat_widths[support.region]=float((np.quantile(h,.95)-np.quantile(h,.05))*1.3+.003*rig.diag)

    def evaluate(self,local,root,full=True):
        t=self.torch;G=[];P=[]
        for j,p in enumerate(self.rig.parents):
            G.append(local[:,j] if p<0 else G[p]@local[:,j])
            P.append(root if p<0 else P[p]+t.einsum('tab,b->ta',G[p],self.heads[j]-self.heads[p]))
        G=t.stack(G,1);P=t.stack(P,1)
        points=t.einsum('tjab,njb->tna',G,self.pc)+t.einsum('nj,tja->tna',self.pw,P)
        V=t.einsum('tjab,njb->tna',G,self.cf)+t.einsum('nj,tja->tna',self.w,P) if full else None
        return G,P,t.cat([P,points],1),V

    def project(self,points):
        t=self.torch;c=points@self.camR.T+self.camt;z=(-c[...,2]).clamp_min(.01)
        return t.stack([self.camera.cx+self.camera.f_px*c[...,0]/z,self.camera.cy-self.camera.f_px*c[...,1]/z],-1)


def solve(rig,profile,local,root,out):
    import torch
    torch.set_num_threads(2)
    m=Model(rig,profile);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=torch.tensor(local,dtype=torch.float64);r0=torch.tensor(root,dtype=torch.float64)
    B=torch.tensor(correction_basis(profile),dtype=torch.float64)
    active=[rig.bone_names.index(n) for n in profile.joint_limits_deg]
    limits=torch.tensor(np.deg2rad(list(profile.joint_limits_deg.values())),dtype=torch.float64)
    angles=torch.nn.Parameter(torch.zeros((B.shape[1],len(active),3),dtype=torch.float64))
    translation=torch.nn.Parameter(torch.zeros((B.shape[1],3),dtype=torch.float64))
    fit=[o for o in profile.observations if o.split=='fit']
    if not fit:raise ValueError('No fitting observations')
    fi=torch.tensor([o.frame for o in fit]);ji=torch.tensor([m.point_names.index(o.point) for o in fit])
    target=torch.tensor([o.uv for o in fit],dtype=torch.float64);sigma=torch.tensor([o.sigma_px for o in fit],dtype=torch.float64)
    eye=torch.eye(3,dtype=torch.float64)
    def motion():
        # Rodrigues using sinc is differentiable at a zero correction.
        a=torch.einsum('tk,kjc->tjc',B,angles).tanh()*limits[None,:,None]/np.sqrt(3)
        x,y,z=a.unbind(-1);zero=torch.zeros_like(x)
        K=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape(*a.shape[:-1],3,3)
        theta=torch.linalg.vector_norm(a,dim=-1)
        R=eye+torch.sinc(theta/np.pi)[...,None,None]*K+.5*torch.sinc(theta/(2*np.pi))[...,None,None].square()*(K@K)
        lookup={j:i for i,j in enumerate(active)}
        L=torch.stack([R[:,lookup[j]]@base[:,j] if j in lookup else base[:,j] for j in range(rig.n_bones)],1)
        delta=B@translation
        return L,r0+delta,a,delta
    # Absolute pose smoothing previously caused backward arches. Penalize only
    # changes to the inferred pose; keep unconstrained local joints unchanged.
    def loss_terms():
        L,rt,a,d=motion();G,P,pts,V=m.evaluate(L,rt)
        residual=(m.project(pts)[fi,ji]-target)/sigma[:,None]
        terms={'image':(torch.sqrt(1+residual.square())-1).mean(),
               'pose_change':(a/.35).square().mean(),
               'root_change':(d/.5).square().mean(),
               'pose_smooth':(torch.diff(a,n=2,dim=0)*profile.fps**2/15).square().mean(),
               'root_smooth':(torch.diff(d,n=2,dim=0)*profile.fps**2/3).square().mean(),
               'floor':(torch.relu(profile.floor_z-V[...,2]).amax(1)/.005).square().mean()}
        heights=[];speeds=[];flat=[]
        for s in profile.supports:
            v=V[s.start:s.end+1,profile.regions[s.region]]
            heights.append(((v[...,2].amin(1)-profile.floor_z)/s.tolerance).square().mean())
            if s.flat:
                spread=torch.quantile(v[...,2],.95,dim=1)-torch.quantile(v[...,2],.05,dim=1)
                flat.append((torch.relu(spread-m.flat_widths[s.region])/.01).square().mean())
            if s.stationary and s.end>s.start:
                speeds.append((torch.diff(v.mean(1),dim=0)[:,:2]*profile.fps/.15).square().mean())
        terms['support']=torch.stack(heights).mean()
        terms['support_slide']=torch.stack(speeds).mean() if speeds else torch.tensor(0.,dtype=torch.float64)
        terms['support_flatness']=torch.stack(flat).mean() if flat else torch.tensor(0.,dtype=torch.float64)
        weights=dict(image=1.,pose_change=.025,root_change=.002,pose_smooth=.02,root_smooth=.02,floor=3.,support=2.,support_slide=.04,support_flatness=2.)
        return sum(terms[k]*w for k,w in weights.items()),terms
    trace=[];start=time.monotonic()
    # Preserve already-feasible controls: choose the lowest actual objective among
    # this single optimizer trajectory; no held-out labels are used in selection.
    loss,terms=loss_terms();best=float(loss.detach());best_state=[angles.detach().clone(),translation.detach().clone()]
    trace.append(dict(step=0,loss=best,terms={k:float(v.detach()) for k,v in terms.items()}))
    opt=torch.optim.Adam([angles,translation],lr=.02)
    for step in range(profile.adam_steps):
        opt.zero_grad();loss,terms=loss_terms()
        if not torch.isfinite(loss):raise ValueError('Nonfinite contact recovery objective')
        if float(loss.detach())<best:
            best=float(loss.detach());best_state=[angles.detach().clone(),translation.detach().clone()]
        loss.backward();opt.step()
        if (step+1)%50==0:
            row=dict(step=step+1,loss=float(loss.detach()),seconds=time.monotonic()-start)
            trace.append(row);print('contact recovery',row,flush=True)
    with torch.no_grad():angles.copy_(best_state[0]);translation.copy_(best_state[1])
    opt=torch.optim.LBFGS([angles,translation],max_iter=profile.lbfgs_steps,max_eval=max(1,profile.lbfgs_steps*2),line_search_fn='strong_wolfe',tolerance_change=1e-10)
    calls=0
    def closure():
        nonlocal calls,best,best_state
        opt.zero_grad();loss,_=loss_terms()
        if not torch.isfinite(loss):raise ValueError('Nonfinite contact recovery refinement')
        if float(loss.detach())<best:
            best=float(loss.detach());best_state=[angles.detach().clone(),translation.detach().clone()]
        loss.backward();calls+=1;return loss
    if profile.lbfgs_steps:opt.step(closure)
    with torch.no_grad():
        angles.copy_(best_state[0]);translation.copy_(best_state[1]);L,rt,a,d=motion();G,P,pts,V=m.evaluate(L,rt)
    final,terms=loss_terms()
    report=dict(status='needs_review',seconds=time.monotonic()-start,objective_initial=trace[0]['loss'],objective_final=float(final.detach()),
                terms={k:float(v.detach()) for k,v in terms.items()},trace=trace,lbfgs_evaluations=calls,
                root_max_correction=float(torch.linalg.vector_norm(d,dim=-1).max()),
                max_local_correction_deg=float(torch.rad2deg(torch.linalg.vector_norm(a,dim=-1)).max()),
                floor_penetration=float(torch.relu(profile.floor_z-V[...,2]).max()),
                scope='Bounded correction of inferred motion. Explicit image/support/ending assumptions; no skin change or automatic acceptance.')
    (out/'optimization.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(out/'motion.npz',local=L.numpy(),R=G.numpy(),position=P.numpy(),fps=profile.fps,
                        root_delta=d.numpy(),angle_coefficients=angles.detach().numpy(),translation_coefficients=translation.detach().numpy())
    np.savez_compressed(out/'baseline.npz',local=local,root=root,fps=profile.fps)
    from . import bvh
    from .stages.fit import build_bvh
    bvh.write(build_bvh(rig,G.numpy(),P.numpy()-rig.heads,profile.fps),out/'motion.bvh')
    projected=m.project(pts).numpy();rows=[]
    for o in profile.observations:
        error=float(np.linalg.norm(projected[o.frame,m.point_names.index(o.point)]-o.uv))
        rows.append(dict(**o.model_dump(),error_px=error))
    (out/'observation-errors.json').write_text(json.dumps(rows,indent=2)+'\n')
    return dict(motion=str(out/'motion.npz'),bvh=str(out/'motion.bvh'),diagnostics=str(out/'optimization.json'),frames=profile.frames,fps=profile.fps)


def recover_motion(rig,rig_path,motion,profile_path,out,source=None):
    p=read_profile(profile_path,rig,rig_path,source)
    local,root=resample_prior(rig,motion,p)
    result=solve(rig,p,local,root,out)
    inputs={str(Path(x).resolve()):digest(x) for x in [rig_path,motion,profile_path,p.source.path,p.camera.path,__file__]}
    Path(out,'recovery-evidence.json').write_text(json.dumps(dict(inputs=inputs,assumptions=p.assumptions,
        services='Local CPU post-inference root and pose correction; no rigging or model inference'),indent=2)+'\n')
    result['evidence']=str(Path(out,'recovery-evidence.json'))
    return result


def skeleton_review(settings,rig,motion_path,profile,out):
    """World-space skeleton over native video; retain root travel in the review."""
    import cv2
    from PIL import Image,ImageDraw
    import subprocess
    z=np.load(motion_path);m=Model(rig,profile);uv=m.camera.project(z['position'].reshape(-1,3)).reshape(*z['position'].shape[:-1],2)/2
    cap=cv2.VideoCapture(str(profile.source.path));source_fps=cap.get(cv2.CAP_PROP_FPS)
    frames=Path(out)/'skeleton_frames';frames.mkdir(exist_ok=True)
    for t,points in enumerate(uv):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(t*source_fps/profile.fps));ok,im=cap.read()
        if not ok:raise ValueError('Cannot read synchronized skeleton source frame')
        image=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((m.camera.width//2,m.camera.height//2))
        draw=ImageDraw.Draw(image)
        for j,p in enumerate(rig.parents):
            if p>=0:draw.line([tuple(map(float,points[p])),tuple(map(float,points[j]))],fill=(245,50,30),width=3)
        draw.text((8,8),f'Recovered world-space skeleton | {t/profile.fps:.2f}s',fill='black')
        image.save(frames/f'{t:04d}.png')
    cap.release()
    for name,fps in [('skeleton.mp4',profile.fps),('skeleton-slow.mp4',profile.fps/2)]:
        subprocess.run([settings.ffmpeg_bin,'-y','-v','error','-framerate',str(fps),'-i',str(frames/'%04d.png'),
                        '-c:v','libx264','-pix_fmt','yuv420p',str(Path(out)/name)],check=True)
    return dict(skeleton_preview=str(Path(out)/'skeleton.mp4'),skeleton_slow=str(Path(out)/'skeleton-slow.mp4'))
