"""Observation-conditioned cyclic completion; preserve all observed bone transforms.

The alternating bilateral assumption is explicit, action-specific and opt-in.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .character_profile import descendants
from .reference_motion import reference_weights
from .rig import mirror_name
from .stages.ik import params_from_result
from .stages.contact_cleanup import fk


def design(frames, period, harmonics=2):
    phase=2*np.pi*np.asarray(frames)/period
    return np.stack([np.ones(len(phase))]+[fn(k*phase) for k in range(1,harmonics+1) for fn in (np.sin,np.cos)],1)


def enough_cycles(valid, period):
    phase=(np.arange(len(valid))/period)%1
    bins=min(16,int(np.floor(period)))
    return valid.sum()>=max(12,1.25*period) and len(np.unique((phase[valid]*bins).astype(int)))>=np.ceil(.8*bins)


def periodic_rotations(local, observed, period, times):
    """Fit in a rotation chart around the observed mean; never read missing poses."""
    source=Rotation.from_rotvec(local[observed]);mean=source.mean()
    delta=(mean.inv()*source).as_rotvec()
    A=design(np.flatnonzero(observed),period)
    coef=np.linalg.lstsq(A,delta,rcond=None)[0]
    return (mean*Rotation.from_rotvec(design(times,period)@coef)).as_matrix()


def anchor_gaps(prediction, local, observed):
    """Join inferred curves to observed pose/velocity using SO(3) residual Hermite curves.

    Only observed values enter the residuals. End gaps use a one-sided linear
    residual continuation; neither rule establishes contact or hidden truth.
    """
    result=prediction.copy();indices=np.flatnonzero(~observed)
    if not len(indices) or not observed.any():return result
    residual=np.zeros_like(local)
    pred=Rotation.from_matrix(prediction[observed])
    residual[observed]=(pred.inv()*Rotation.from_rotvec(local[observed])).as_rotvec()
    for gap in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
        left=int(gap[0])-1;right=int(gap[-1])+1
        has_left=left>=0;has_right=right<len(local)
        dl=residual[left]-residual[left-1] if has_left and left>0 and observed[left-1] else np.zeros(3)
        dr=residual[right+1]-residual[right] if has_right and right+1<len(local) and observed[right+1] else np.zeros(3)
        if has_left and has_right:
            span=right-left;u=((gap-left)/span)[:,None]
            correction=(2*u**3-3*u**2+1)*residual[left]+(u**3-2*u**2+u)*span*dl+(-2*u**3+3*u**2)*residual[right]+(u**3-u**2)*span*dr
        elif has_left:correction=residual[left]+(gap-left)[:,None]*dl
        else:correction=residual[right]+(gap-right)[:,None]*dr
        result[gap]=(Rotation.from_matrix(prediction[gap])*Rotation.from_rotvec(correction)).as_matrix()
    return result


def complete(rig,R,t,views,period,pairs):
    if not np.isfinite(period) or period<4:raise ValueError('Invalid cyclic period')
    T=len(R);ix={n:i for i,n in enumerate(rig.bone_names)}
    if R.shape!=(T,rig.n_bones,3,3) or t.shape!=(T,rig.n_bones,3) or T<4 or not np.isfinite(R).all() or not np.isfinite(t).all():
        raise ValueError('Invalid motion shape or nonfinite transforms')
    used=set()
    for pair in pairs:
        if len(pair)!=2 or any(n not in ix for n in pair) or mirror_name(pair[0])!=pair[1]:
            raise ValueError('Invalid anatomical completion pair')
        for name in pair:
            subtree=set(descendants(rig,name))
            if used & subtree:raise ValueError('Completion pairs must have disjoint subtrees')
            used |= subtree
    local,root=params_from_result(rig,R,t);new=local.copy()
    _,counts=reference_weights(rig,views,T);changes=[];modified=np.zeros((T,rig.n_bones),bool)
    S=np.diag([-1.,1.,1.])
    # Reflection is defined only for declared X-left, Z-up target rigs.
    if not np.allclose(rig.arm_world,np.eye(4),atol=1e-8):raise ValueError('Completion profile requires identity armature and X-left/Z-up coordinates')
    for left,right in pairs:
        if left not in ix or right not in ix:raise ValueError('Unknown completion pair')
        for target,donor in [(left,right),(right,left)]:
            missing=counts[:,ix[target]]<4;observed=~missing
            if not missing.any():continue
            source=target;mode='same_limb_other_cycles';valid=observed;times=np.arange(T,dtype=float)
            if not enough_cycles(valid,period):
                source=donor;mode='opposite_limb_half_cycle';valid=counts[:,ix[donor]]>=4;times=times-period/2
                if not enough_cycles(valid,period):
                    changes.append({'target':target,'applied':False,'reason':'Insufficient observed cycles or phase coverage on target and donor'})
                    continue
            bones=descendants(rig,target)
            for b in bones:
                name=rig.bone_names[b];source_name=name if source==target else mirror_name(name)
                if source_name not in ix:raise ValueError('Missing anatomical mirror for '+name)
                prediction=periodic_rotations(local[:,ix[source_name]],valid,period,times)
                if source!=target:prediction=S@prediction@S
                prediction=anchor_gaps(prediction,local[:,b],observed)
                new[missing,b]=Rotation.from_matrix(prediction[missing]).as_rotvec()
                modified[missing,b]=True
            changes.append({'target':target,'source':source,'mode':mode,'applied':True,
                            'missing_frames':np.flatnonzero(missing).tolist(),'observed_source_frames':np.flatnonzero(valid).tolist()})
    out_R,out_t=fk(rig,new,root)
    # Even FK roundoff is excluded from the frozen observed/control transforms.
    out_R[~modified]=R[~modified];out_t[~modified]=t[~modified]
    report={'status':'experimental_needs_review','period_frames':float(period),'pairs':pairs,'changes':changes,
            'gap_boundary_policy':'Observed pose/velocity residual anchoring; one-sided continuation at clip edges',
            'modified_bone_frames':int(modified.sum()),'frozen_bone_frames_exact':bool(np.array_equal(out_R[~modified],R[~modified]) and np.array_equal(out_t[~modified],t[~modified])),
            'assumptions':['Steady periodic action, two-harmonic rotation curve.','Bilateral limbs alternate by half a cycle; invalid for bounds, turns or asymmetric gestures.',
                           'Observed means >=4 accepted points with >25% descendant influence; this does not establish correct depth or identity.',
                           'Only missing intervals are changed. Skin vertices influenced by both changed and frozen bones can still move.']}
    return out_R,out_t,report
