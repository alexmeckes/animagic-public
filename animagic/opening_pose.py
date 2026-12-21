"""Opt-in, phase-limited reference registration after motion recovery.

The supplied reference must describe the source's opening, not a universal upright
prior. A reviewed static opening is anchored to its reference; a smooth
release leaves every key from release_end onward byte-identical to the input.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pydantic import Field, model_validator
from .measurements import Strict, PinnedFile, digest


class OpeningProfile(Strict):
    version: int = 1
    rig_sha256: str
    source: PinnedFile
    reference: PinnedFile  # NPZ: R[J,3,3], root[3], bone_names[J]
    reference_image: PinnedFile
    fps: float = Field(gt=0)
    frames: int = Field(ge=4)
    hold_until: int = Field(ge=0)
    release_end: int = Field(gt=0)
    other_release_end: int | None = None  # root and bones outside posture_bones
    check_until: int = Field(ge=0)
    posture_bones: list[str] = Field(min_length=1)
    orientation_limit_deg: float = Field(gt=0, lt=90)
    assumptions: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def intervals(self):
        if self.version != 1 or not self.check_until <= self.hold_until < self.release_end < self.frames:
            raise ValueError('Invalid opening/reference interval')
        if self.other_release_end is not None and not self.hold_until < self.other_release_end <= self.release_end:
            raise ValueError('Invalid secondary release interval')
        if len(set(self.posture_bones)) != len(self.posture_bones):
            raise ValueError('Duplicate posture bone')
        return self


def read_profile(path, rig, rig_path, source=None):
    path=Path(path).resolve();p=OpeningProfile.model_validate_json(path.read_text())
    if digest(rig_path)!=p.rig_sha256:raise ValueError('Opening rig hash mismatch')
    for ref in (p.source,p.reference,p.reference_image):
        ref.path=(path.parent/ref.path).resolve()
        if digest(ref.path)!=ref.sha256:raise ValueError('Opening reference/source changed')
    if source and digest(source)!=p.source.sha256:raise ValueError('Opening source mismatch')
    if not set(p.posture_bones)<=set(rig.bone_names):raise ValueError('Unknown opening posture bone')
    z=np.load(p.reference.path)
    R=z['R'];rt=z['root']
    if list(z['bone_names'])!=rig.bone_names or R.shape!=(rig.n_bones,3,3) or rt.shape!=(3,):
        raise ValueError('Opening reference rig/order mismatch')
    if not np.isfinite(R).all() or not np.isfinite(rt).all() or not np.allclose(R.swapaxes(-1,-2)@R,np.eye(3),atol=1e-7) or not np.allclose(np.linalg.det(R),1,atol=1e-7):
        raise ValueError('Invalid opening reference rotations/root')
    return p


def phase_weights(p, end=None):
    end=p.release_end if end is None else end
    u=np.clip((np.arange(p.frames)-p.hold_until)/(end-p.hold_until),0,1)
    return 1-(6*u**5-15*u**4+10*u**3)


def fk(rig,R,root):
    P=np.empty((*R.shape[:2],3),dtype=R.dtype)
    for j,parent in enumerate(rig.parents):
        P[:,j]=root if parent<0 else P[:,parent]+np.einsum('tab,b->ta',R[:,parent],rig.heads[j]-rig.heads[parent])
    return P


def measure(rig,p,R,reference):
    rows={}
    for name in p.posture_bones:
        j=rig.bone_names.index(name)
        a=np.rad2deg(Rotation.from_matrix(R[:p.check_until+1,j]@reference[j].T).magnitude())
        rows[name]=dict(first_deg=float(a[0]),peak_deg=float(a.max()),mean_deg=float(a.mean()),passed=bool(a.max()<=p.orientation_limit_deg))
    return dict(passed=all(r['passed'] for r in rows.values()),bones=rows,threshold_deg=p.orientation_limit_deg,
                frames=[0,p.check_until],scope='Global orientation distance to reviewed opening reference, not pure forward pitch; only declared opening interval.')


def register(rig,p,R,position):
    ref=np.load(p.reference.path);w=phase_weights(p)
    other=phase_weights(p,p.other_release_end)
    weights=np.stack([w if name in p.posture_bones else other for name in rig.bone_names],axis=1)
    # All joints participate in one coherent hierarchy, including pelvis, spine,
    # neck and limbs. No independent joint translations or altered bone lengths.
    delta=Rotation.from_matrix((ref['R'][None]@R.swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(p.frames,rig.n_bones,3)
    correction=Rotation.from_rotvec((weights[:,:,None]*delta).reshape(-1,3)).as_matrix().reshape(R.shape)
    result=correction@R
    root=position[:,0]+other[:,None]*(ref['root']-position[:,0])
    P=fk(rig,result,root)
    # Exact preservation is part of the contract, not just close interpolation.
    result[p.release_end:]=R[p.release_end:];P[p.release_end:]=position[p.release_end:]
    return result,P


def recover(rig,rig_path,motion,profile_path,out,source=None):
    p=read_profile(profile_path,rig,rig_path,source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    z=np.load(motion);R=z['R'];P=z['position'];ref=np.load(p.reference.path)['R']
    if len(R)!=p.frames or not np.isclose(float(z['fps']),p.fps):raise ValueError('Opening motion timing mismatch')
    if not np.isfinite(R).all() or not np.isfinite(P).all():raise ValueError('Nonfinite opening motion')
    if not np.allclose(fk(rig,R,P[:,0]),P,atol=1e-7):raise ValueError('Opening input violates rig FK')
    G,Q=register(rig,p,R,P);local=G.copy()
    for j,parent in enumerate(rig.parents):
        if parent>=0:local[:,j]=G[:,parent].swapaxes(-1,-2)@G[:,j]
    np.savez_compressed(out/'motion.npz',R=G,position=Q,local=local,fps=p.fps)
    from . import bvh
    from .stages.fit import build_bvh
    bvh.write(build_bvh(rig,G,Q-rig.heads,p.fps),out/'motion.bvh')
    report=dict(before=measure(rig,p,R,ref),after=measure(rig,p,G,ref),
                later_keys_unchanged=bool(np.array_equal(R[p.release_end:],G[p.release_end:]) and np.array_equal(P[p.release_end:],Q[p.release_end:])),
                release_end=p.release_end,other_release_end=p.other_release_end,hold_until=p.hold_until,
                limitation='Reference alignment with a declared phase; no learned neutral detector, contact solver, skin repair or generalization claim.')
    report['passed']=report['after']['passed'] and report['later_keys_unchanged']
    (out/'opening-check.json').write_text(json.dumps(report,indent=2)+'\n')
    paths=[rig_path,motion,profile_path,p.reference.path,p.reference_image.path,p.source.path,__file__]
    (out/'evidence.json').write_text(json.dumps(dict(inputs={str(Path(x).resolve()):digest(x) for x in paths},assumptions=p.assumptions),indent=2)+'\n')
    return dict(motion=str(out/'motion.npz'),bvh=str(out/'motion.bvh'),diagnostics=str(out/'opening-check.json'),
                evidence=str(out/'evidence.json'),frames=p.frames,fps=p.fps)
