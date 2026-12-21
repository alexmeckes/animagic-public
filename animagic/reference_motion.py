"""Retargeted action exemplars and timing fit; no evaluation truth enters fitting."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import minimize
from .stages.contact_cleanup import fk
from .stages.ik import params_from_result


def align(a, b):
    a=np.asarray(a,float);b=np.asarray(b,float);a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
    axis=np.cross(a,b);n=np.linalg.norm(axis);dot=np.clip(a@b,-1,1)
    if n<1e-9:
        if dot>0:return np.eye(3)
        axis=np.cross(a,np.eye(3)[np.argmin(abs(a))]);axis/=np.linalg.norm(axis)
        return Rotation.from_rotvec(np.pi*axis).as_matrix()
    return Rotation.from_rotvec(axis/n*np.arctan2(n,dot)).as_matrix()


def retarget(rig, source, mapping, segments, left_hips):
    si={n:i for i,n in enumerate(source['names'])};ti={n:i for i,n in enumerate(rig.bone_names)}
    left=source['heads'][si[left_hips[0]]]-source['heads'][si[left_hips[1]]];left[2]=0;left/=np.linalg.norm(left)
    up=np.array([0,0,1]);Q=np.stack([left,np.cross(up,left),up],1).T
    sR=Q@source['R']@Q.T;sP=source['P']@Q.T;heads=source['heads']@Q.T
    desired={ti[t]:sR[:,si[s]] for t,s in mapping.items()}
    for a,b,sa,sb in segments:
        target=rig.heads[ti[b]]-rig.heads[ti[a]]
        vectors=sP[:,si[sb]]-sP[:,si[sa]]
        base=sR[:,si[sa]]@align(target,heads[si[sb]]-heads[si[sa]])
        # Source IK effectors can be outside the deform hierarchy; use evaluated joints.
        desired[ti[a]]=np.stack([align(d@target,v)@d for d,v in zip(base,vectors)])
    leg_segments=segments[:4]
    scale=sum(np.linalg.norm(rig.heads[ti[b]]-rig.heads[ti[a]]) for a,b,sa,sb in leg_segments)/sum(np.linalg.norm(heads[si[sb]]-heads[si[sa]]) for a,b,sa,sb in leg_segments)
    hip_name=mapping['Hip'];shift=(sP[:,si[hip_name]]-heads[si[hip_name]])*scale
    shift[:,:2]-=shift[:,:2].mean(0)
    Ds=[];Ps=[]
    for b,p in enumerate(rig.parents):
        Ds.append(desired.get(b,np.repeat(np.eye(3)[None],len(sR),0) if p<0 else Ds[p]))
        Ps.append(rig.heads[b]+shift if p<0 else np.einsum('tij,j->ti',Ds[p],rig.heads[b]-rig.heads[p])+Ps[p])
    R=np.stack(Ds,1);t=np.stack(Ps,1)-rig.heads
    errors={}
    for a,b,sa,sb in segments:
        v=t[:,ti[b]]+rig.heads[ti[b]]-t[:,ti[a]]-rig.heads[ti[a]];v/=np.linalg.norm(v,axis=-1,keepdims=True)
        w=sP[:,si[sb]]-sP[:,si[sa]];w/=np.linalg.norm(w,axis=-1,keepdims=True)
        errors[a]=float(np.degrees(np.arccos(np.clip((v*w).sum(-1),-1,1))).max())
    local,root=params_from_result(rig,R,t)
    return local,root,{'scale':float(scale),'segment_direction_max_error_deg':errors}


class CyclicExemplar:
    def __init__(self, path, rig):
        z=np.load(path);self.path=str(path)
        if list(z['bone_names'])!=rig.bone_names:raise ValueError('Exemplar bone correspondence differs')
        self.local=z['local'];self.root=z['root'];self.period=float(z['period_frames'])
        if self.period<3 or len(self.local)<np.ceil(self.period)+1:raise ValueError('Exemplar must include at least one whole cycle plus interpolation neighbor')
        if not np.isfinite(self.local).all() or not np.isfinite(self.root).all():raise ValueError('Nonfinite exemplar')
        # Retargeting from another bind pose can retain a large static origin offset.
        # Preserve authored motion variation; fit target registration from observations.
        self.root=self.root-self.root[:int(np.ceil(self.period))].mean(0)
        self.rig=rig
    def sample(self, T, period, phase):
        time=(np.arange(T)/period+phase)%1*self.period
        lo=np.floor(time).astype(int);alpha=time-lo
        # Interpolate rotations on SO(3), including the stored cyclic neighbor.
        A=Rotation.from_rotvec(self.local[lo].reshape(-1,3));B=Rotation.from_rotvec(self.local[lo+1].reshape(-1,3))
        delta=(A.inv()*B).as_rotvec().reshape(T,-1,3)
        local=(A*Rotation.from_rotvec((delta*alpha[:,None,None]).reshape(-1,3))).as_rotvec().reshape(T,-1,3)
        root=self.root[lo]*(1-alpha[:,None])+self.root[lo+1]*alpha[:,None]
        return local,root


def fit_timing(rig, exemplar, view, fps, *, period_seconds=(.45,1.5), max_points=180):
    """Fit cadence/phase/root registration to visible tracks; freeze before recovery."""
    from .stages.ik import IKModel
    import torch
    cam=view['cams'];tracks=np.asarray(view['tracks']);T=len(tracks)
    accepted=np.asarray(view.get('observation_mask',np.ones(tracks.shape[:2],bool))) & (view['visibility']>=.5) & np.isfinite(tracks).all(-1)
    good=np.flatnonzero(accepted.sum(0)>=max(3,T//4))
    if len(good)<12:raise ValueError('Insufficient visible evidence to fit a reference action')
    cols=good[np.linspace(0,len(good)-1,min(max_points,len(good)),dtype=int)]
    ids=np.asarray(view['vert_idx'])[cols];mask=accepted[:,cols];xy=np.where(mask[:,:,None],tracks[:,cols],0)
    model=IKModel(rig,cam,ids);weights=model.wk.numpy();bones=model.bidx.numpy()
    rest=rig.verts_arm[ids,None]-rig.heads[bones]
    def project(local,root):
        R,t=fk(rig,local,root);P=t+rig.heads
        vertices=(weights[None,:,:,None]*(np.einsum('tnkij,nkj->tnki',R[:,bones],rest)+P[:,bones])).sum(2)
        return np.stack([cam.project(rig.arm_to_world(v)) for v in vertices])
    cache={}
    def objective(x, result=False):
        period,phase=x[:2];local,root=exemplar.sample(T,period,phase)
        px=project(local,root)
        # Robust screen registration is fit from evidence; it does not change cadence.
        offset=np.median((xy-px)[mask],axis=0);error=np.linalg.norm((px+offset-xy)[mask],axis=-1)
        loss=float(np.mean(np.minimum(error,60)**2))
        return (loss,offset,local,root) if result else loss
    candidates=[]
    for period in np.linspace(fps*period_seconds[0],fps*period_seconds[1],18):
        for phase in np.linspace(0,1,16,endpoint=False):candidates.append((objective([period,phase]),period,phase))
    best=min(candidates);opt=minimize(objective,best[1:],method='Nelder-Mead',bounds=[(fps*period_seconds[0],fps*period_seconds[1]),(best[2]-.2,best[2]+.2)],options={'maxiter':80,'xatol':1e-3,'fatol':1e-2})
    loss,offset,local,root=objective(opt.x,True)
    # Convert the screen-space offset at rest-center depth to a camera-plane translation.
    depth=-cam.to_camera(rig.verts_world.mean(0)[None])[0,2]
    world=cam.R_wc.T@np.array([offset[0]*depth/cam.f_px,-offset[1]*depth/cam.f_px,0])
    root=root+np.linalg.solve(rig.arm_world[:3,:3],world)
    return local,root,{'period_frames':float(opt.x[0]),'phase_cycles':float(opt.x[1]%1),'robust_fit_loss_px2':loss,
        'screen_registration_px':offset.tolist(),'fit_points':len(cols),'source':'visible tracks only',
        'assumptions':['One steady cyclic action with a fixed camera.','Exemplar supplies unobserved coordination/style; this is inferred, not source truth.'],
        'search':'Fixed 18-period x 16-phase initialization; one bounded 80-evaluation local timing refinement.'}


def reference_weights(rig, views, T):
    """A local joint affects its descendant skin; missing evidence increases prior weight."""
    counts=np.zeros((T,rig.n_bones))
    for view in views:
        ids=np.asarray(view['vert_idx']);mask=np.asarray(view.get('observation_mask',np.ones(view['tracks'].shape[:2],bool)))
        accepted=mask&(view['visibility']>=.5)&np.isfinite(view['tracks']).all(-1)
        frames=np.asarray(view.get('frame_map',np.arange(len(accepted))))
        for bone in range(rig.n_bones):
            below={bone}
            for b,p in enumerate(rig.parents):
                if p in below:below.add(b)
            influenced=rig.weights[ids][:,sorted(below)].sum(1)>.25
            np.add.at(counts[:,bone],frames,accepted[:,influenced].sum(1))
    confidence=np.clip(counts/20,0,1)
    return .04+1.96*(1-confidence),counts
