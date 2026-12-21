"""Opt-in axial-roll continuity with exact segment-direction preservation.

This does not infer anatomical twist or repair noisy joint trajectories. A body
frame supplies rigid-turn covariance; axial roll remains a weak orientation prior.
"""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
from .pose_decode import _swing


def stabilize_axial_roll(rotations, body_frames, rest_axis, *, strength=4.0,
                         max_change_deg=30.0):
    """Smooth only axial roll in a transported, body-relative orientation frame.

    Preserve first/last orientation and every frame's rotated rest_axis. The
    bounded least-squares objective penalizes second differences, so constant
    roll velocity and a whole-character turn remain unchanged. Inputs [T,3,3].
    """
    r=np.asarray(rotations,float);body=np.asarray(body_frames,float)
    axis=np.asarray(rest_axis,float)
    if r.ndim!=3 or r.shape[1:]!=(3,3) or body.shape!=r.shape or len(r)<3:
        raise ValueError('Expected matching rotations/body frames [T,3,3], T>=3')
    if axis.shape!=(3,) or np.linalg.norm(axis)<1e-10 or not np.isfinite(axis).all():
        raise ValueError('Expected nonzero finite rest axis')
    if not np.isfinite(r).all() or not np.isfinite(body).all() or strength<0 or max_change_deg<=0:
        raise ValueError('Invalid rotations or regularization parameters')
    for value in [r,body]:
        if not np.allclose(value.transpose(0,2,1)@value,np.eye(3),atol=1e-6) or not np.allclose(np.linalg.det(value),1,atol=1e-6):
            raise ValueError('Expected proper rotation matrices')
    axis=axis/np.linalg.norm(axis);local=body.transpose(0,2,1)@r
    direction=local@axis
    ref_axis=np.eye(3)[np.argmin(abs(axis))];ref_axis-=axis*(ref_axis@axis);ref_axis/=np.linalg.norm(ref_axis)
    transport=np.empty_like(local);transport[0]=local[0]
    for i in range(1,len(r)):
        if direction[i-1]@direction[i]<-0.999999:
            raise ValueError('Antipodal consecutive directions have ambiguous transport')
        transport[i]=_swing(direction[i-1],direction[i])@transport[i-1]
    a=transport@ref_axis;b=local@ref_axis
    angle=np.unwrap(np.arctan2(np.einsum('ti,ti->t',direction,np.cross(a,b)),np.einsum('ti,ti->t',a,b)))
    n=len(angle);d2=np.diff(np.eye(n),n=2,axis=0)
    design=np.vstack([np.eye(n),np.sqrt(strength)*d2]);target=np.r_[angle,np.zeros(n-2)]
    # Explicitly hold endpoints; bounded solution does not silently exceed fidelity.
    endpoints=np.array([0,n-1]);free=np.arange(1,n-1)
    rhs=target-design[:,endpoints]@angle[endpoints]
    cap=np.deg2rad(max_change_deg)
    fit=lsq_linear(design[:,free],rhs,bounds=(angle[free]-cap,angle[free]+cap),tol=1e-10)
    if not fit.success:raise RuntimeError(f'Axial-roll solve failed: {fit.message}')
    smooth=angle.copy();smooth[free]=fit.x
    delta=smooth-angle
    correction=Rotation.from_rotvec(direction*delta[:,None]).as_matrix()
    result=body@correction@local
    result[endpoints]=r[endpoints]
    return result,dict(raw_twist_radians=angle,smoothed_twist_radians=smooth,
                       correction_degrees=np.degrees(delta),cost=float(fit.cost))
