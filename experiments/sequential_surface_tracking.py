"""Sequential geometric tracking with frozen local ownership per transition.

Ownership is inferred from previous geometry, not anatomical ground truth.
"""
import numpy as np
from scipy.spatial import cKDTree
from experiments.surface_guided_tracking import SurfaceTracker, target_surface, normals

def rigid_fit(source, target, iterations=40, samples=8000):
    """One locally initialized, trimmed symmetric rigid ICP; no yaw sweep."""
    rng=np.random.default_rng(442)
    a=source[rng.choice(len(source),min(samples,len(source)),replace=False)].copy()
    b=target[rng.choice(len(target),min(samples,len(target)),replace=False)]
    original=a.copy();rotation=np.eye(3);translation=b.mean(0)-a.mean(0);a+=translation
    tree=cKDTree(b);history=[]
    for i in range(iterations):
        df,j=tree.query(a,workers=4);dr,k=cKDTree(a).query(b,workers=4)
        goodf=df<=np.percentile(df,75);goodr=dr<=np.percentile(dr,75)
        x=np.concatenate([a[goodf],a[k[goodr]]]);y=np.concatenate([b[j[goodf]],b[goodr]])
        xc=x.mean(0);yc=y.mean(0);u,_,vt=np.linalg.svd((x-xc).T@(y-yc))
        q=vt.T@u.T
        if np.linalg.det(q)<0:vt[-1]*=-1;q=vt.T@u.T
        t=yc-xc@q.T;a=a@q.T+t
        rotation=q@rotation;translation=translation@q.T+t
        history.append(float((df[goodf].mean()+dr[goodr].mean())/2))
        if np.linalg.norm(q-np.eye(3))+np.linalg.norm(t)<1e-6:break
    assert np.max(abs(a-(original@rotation.T+translation)))<1e-8
    return source@rotation.T+translation,dict(rotation=rotation.tolist(),translation=translation.tolist(),iterations=len(history),trimmed_distance_history=history)

class SequentialTracker(SurfaceTracker):
    def __init__(self,rest,faces,**kwargs):
        # Each direction gets equal attraction; ShapeFit factors the total weight.
        super().__init__(rest,faces,**kwargs)
        self.direction_weight=self.surface_weight/2

    def step(self,previous,target_vertices,target_faces):
        p,pn,eligible,info=target_surface(target_vertices,target_faces,self.component_limit)
        seed,rigid=rigid_fit(previous,p[eligible])
        y=seed.copy();tree=cKDTree(p)
        # Fixed for this transition. Subsequent fits cannot freely relabel target
        # points onto a distant part of the original connected mesh.
        _,owner=cKDTree(seed).query(p,workers=4)
        rng=np.random.default_rng(442)
        reverse_ids=rng.choice(len(p),min(30000,len(p)),replace=False)
        rp=p[reverse_ids];rn=pn[reverse_ids];re=eligible[reverse_ids];ro=owner[reverse_ids]
        history=[]
        def allowed(a,b):return np.asarray(self.allowed[a,b]).ravel()>0
        for it in range(self.iterations):
            yn=normals(y,self.faces);ytree=cKDTree(y)
            distance,index=tree.query(y,workers=4);q=p[index]
            _,back=ytree.query(q,workers=4)
            local=allowed(np.arange(len(y)),owner[index]);reciprocal=allowed(np.arange(len(y)),back)
            facing=np.einsum('ij,ij->i',yn,pn[index])>=self.normal_limit
            valid=(distance<self.distance_limit)&facing&local&reciprocal&eligible[index]
            fw=np.maximum(0,1-(distance/self.distance_limit)**2)**2*valid
            forward=fw[:,None]*q+(1-fw[:,None])*y
            rd,ri=ytree.query(rp,workers=4)
            rv=(rd<self.distance_limit)&(np.einsum('ij,ij->i',rn,yn[ri])>=self.normal_limit)&allowed(ri,ro)&re
            rw=np.maximum(0,1-(rd/self.distance_limit)**2)**2*rv
            counts=np.bincount(ri,minlength=len(y));weights=np.bincount(ri,weights=rw,minlength=len(y))
            sums=np.column_stack([np.bincount(ri,weights=rw*rp[:,axis],minlength=len(y)) for axis in range(3)])
            strength=weights/np.maximum(counts,1)
            reverse=sums/np.maximum(counts[:,None],1)+(1-strength[:,None])*y
            s=self.shape;rotations=s.rotations(y)
            desired=np.einsum('eij,ej->ei',.5*(rotations[s.a]+rotations[s.b]),s.d)
            new=s.solve(s.B.T@(s.w[:,None]*desired)+self.direction_weight*(forward+reverse)+self.prediction_weight*seed)
            assert np.isfinite(new).all()
            change=np.linalg.norm(new-y,axis=1)/self.height
            history.append(dict(iteration=it,forward_coverage=float(valid.mean()),reverse_coverage=float(rv.mean()),
                ownership_rejected_fraction=float((~local).mean()),step_max_over_height=float(change.max()),
                mesh_to_target_nn_p95_over_height=float(np.percentile(distance,95)/self.height),
                target_to_mesh_nn_p95_over_height=float(np.percentile(rd,95)/self.height)))
            y=new
            if change.max()<1e-6:break
        return y,dict(rigid=rigid,target=info,iterations=len(history),converged=history[-1]['step_max_over_height']<1e-6,history=history),dict(
            valid=valid,confidence=fw,target_index=index,target_owner=owner,reverse_sample_ids=reverse_ids,reverse_valid=rv,reverse_source_index=ri,seed=seed)
