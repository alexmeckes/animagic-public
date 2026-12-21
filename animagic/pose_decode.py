"""Opt-in geometric joint-to-rotation decoding with explicit anatomical hinges.

Rotations are deltas in common rest armature axes, not bone-tail frames.
Target directions are retained with physical rest lengths; inconsistent endpoints
are not optimized into folded limbs. Leaf orientations remain reference priors.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Hinge:
    upper: int
    joint: int
    end: int
    axis: tuple[float, float, float]
    limits_deg: tuple[float, float]


def _unit(v):
    norm=np.linalg.norm(v)
    if norm<1e-10: raise ValueError('Zero-length direction')
    return v/norm


def _swing(a,b):
    a=_unit(a);b=_unit(b);v=np.cross(a,b);s=np.linalg.norm(v);c=np.clip(a@b,-1.,1.)
    if s<1e-10:
        if c>0:return np.eye(3)
        axis=_unit(np.cross(a,np.eye(3)[np.argmin(abs(a))]))
        return Rotation.from_rotvec(axis*np.pi).as_matrix()
    return Rotation.from_rotvec(v/s*np.arctan2(s,c)).as_matrix()


def _angle(u,v,axis,target_cos,limits,previous):
    """Solve u dot Rot(axis,theta)v = target_cos within explicit limits."""
    gamma=(u@axis)*(axis@v);alpha=u@v-gamma;beta=u@np.cross(axis,v)
    amplitude=np.hypot(alpha,beta);phase=np.arctan2(beta,alpha);lo,hi=limits
    candidates=[lo,hi]
    if amplitude>1e-12:
        offset=np.arccos(np.clip((target_cos-gamma)/amplitude,-1,1))
        for shift in [-2*np.pi,0,2*np.pi]:
            candidates.extend([phase+offset+shift,phase-offset+shift,phase+shift,phase+np.pi+shift])
    candidates=np.array([x for x in candidates if lo-1e-10<=x<=hi+1e-10])
    candidates=np.clip(candidates,lo,hi)
    errors=abs(alpha*np.cos(candidates)+beta*np.sin(candidates)+gamma-target_cos)
    best=candidates[errors<=errors.min()+1e-10]
    return float(best[np.argmin(abs(best-previous))]),float(errors.min())


def decode_joints(heads,parents,target,hinges=(),plane_epsilon=np.sin(np.deg2rad(5))):
    """Return positions, global/local delta rotations and uncertainty diagnostics.

    Input is a continuous [frames,joints,3] sequence in rest armature coordinates.
    Root translation is copied from target. Hinges must be disjoint three-joint
    chains with a single upper child. Unreliable bend-plane roll is carried from
    the preceding frame; first-frame roll comes from the parent/reference frame.
    This is an opt-in decoder, not a complete noisy-pose or contact solver.
    """
    heads=np.asarray(heads,float);parents=np.asarray(parents);target=np.asarray(target,float)
    if heads.ndim!=2 or heads.shape[1]!=3 or parents.shape!=(len(heads),) or target.ndim!=3 or target.shape[1:]!=heads.shape or not len(target):
        raise ValueError('Expected heads [J,3], parents [J], target [T,J,3]')
    if not np.isfinite(heads).all() or not np.isfinite(target).all():raise ValueError('Nonfinite pose')
    if parents.dtype.kind not in 'iu' or parents[0]!=-1 or any(p<0 or p>=j for j,p in enumerate(parents[1:],1)):
        raise ValueError('Expected one root and topologically ordered hierarchy')
    if not 0<plane_epsilon<1:raise ValueError('Invalid bend-plane threshold')
    children=[np.flatnonzero(parents==j) for j in range(len(heads))]
    if np.any(np.linalg.norm(heads[1:]-heads[parents[1:]],axis=1)<1e-10):raise ValueError('Zero rest segment')
    upper={};middle={}
    for h in hinges:
        a,b,c=h.upper,h.joint,h.end;axis=np.asarray(h.axis,float);limits=np.deg2rad(h.limits_deg)
        if min(a,b,c)<0 or max(a,b,c)>=len(heads) or parents[b]!=a or parents[c]!=b or list(children[a])!=[b] or list(children[b])!=[c]:
            raise ValueError('Hinge requires a connected single-child upper and middle')
        if a in upper or b in middle or a in middle or b in upper:raise ValueError('Overlapping hinges')
        if axis.shape!=(3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis),1) or limits.shape!=(2,) or not np.isfinite(limits).all() or limits[0]>=limits[1]:
            raise ValueError('Invalid hinge axis or limits')
        upper[a]=(h,axis,limits);middle[b]=a
    T,J=target.shape[:2];R=np.tile(np.eye(3),(T,J,1,1));local=R.copy();positions=np.zeros_like(target)
    angles=np.full((T,J),np.nan);weak=np.zeros((T,J),bool);missing=np.zeros((T,J),bool);cos_residual=np.zeros((T,J))
    for t in range(T):
        prescribed={}
        for j,parent in enumerate(parents):
            parentR=np.eye(3) if parent<0 else R[t,parent]
            if j in prescribed:D=prescribed[j]
            elif j in upper:
                h,axis,limits=upper[j];a,b,c=h.upper,h.joint,h.end
                u0=_unit(heads[b]-heads[a]);v0=_unit(heads[c]-heads[b])
                u=target[t,b]-target[t,a];v=target[t,c]-target[t,b]
                seed=R[t-1,j] if t else parentR
                previous=angles[t-1,b] if t else 0.
                if min(np.linalg.norm(u),np.linalg.norm(v))<1e-10:
                    missing[t,j]=True;theta=float(np.clip(previous,*limits));D=seed
                    if np.linalg.norm(u)>1e-10:D=_swing(seed@u0,u)@seed
                else:
                    u=_unit(u);v=_unit(v);theta,residual=_angle(u0,v0,axis,float(u@v),limits,previous)
                    cos_residual[t,b]=residual
                    hingeR=Rotation.from_rotvec(axis*theta).as_matrix()
                    # Transport an existing orientation, then solve only axial roll.
                    D=_swing(seed@u0,u)@seed;base=D@hingeR@v0
                    bp=base-(base@u)*u;vp=v-(v@u)*u
                    if min(np.linalg.norm(bp),np.linalg.norm(vp))<plane_epsilon:weak[t,b]=True
                    else:
                        phi=np.arctan2(u@np.cross(bp,vp),bp@vp)
                        D=Rotation.from_rotvec(u*phi).as_matrix()@D
                angles[t,b]=theta;prescribed[b]=D@Rotation.from_rotvec(axis*theta).as_matrix()
            elif len(children[j]):
                rest=heads[children[j]]-heads[j];wanted=target[t,children[j]]-target[t,j]
                valid=np.linalg.norm(wanted,axis=1)>1e-10;rest=rest[valid];wanted=wanted[valid]
                if not len(rest):missing[t,j]=True;D=R[t-1,j] if t else parentR
                elif len(rest)==1:
                    D=_swing(parentR@rest[0],wanted[0])@parentR
                else:
                    rest=rest/np.linalg.norm(rest,axis=1,keepdims=True);wanted=wanted/np.linalg.norm(wanted,axis=1,keepdims=True)
                    u,_,vt=np.linalg.svd(rest.T@wanted);D=vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
            else:D=parentR
            R[t,j]=D;local[t,j]=parentR.T@D
            positions[t,j]=target[t,j] if parent<0 else positions[t,parent]+parentR@(heads[j]-heads[parent])
    leaves=[j for j,c in enumerate(children) if not len(c)]
    return dict(position=positions,R=R,local=local,hinge_angles=angles,weak_bend_plane=weak,
        missing_direction=missing,hinge_cosine_residual=cos_residual,unobserved_leaf_joints=np.array(leaves,int))
