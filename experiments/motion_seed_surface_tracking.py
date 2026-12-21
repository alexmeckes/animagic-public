"""Unchanged sequential surface refinement, initialized by an external motion seed."""
import numpy as np
from scipy.spatial import cKDTree
from experiments.sequential_surface_tracking import SequentialTracker
from experiments.surface_guided_tracking import target_surface,normals

class MotionSeedTracker(SequentialTracker):
    def step(self,seed,target_vertices,target_faces):
        p,pn,eligible,info=target_surface(target_vertices,target_faces,self.component_limit)
        seed=np.asarray(seed,dtype=float).copy()
        assert seed.shape==self.shape.rest.shape and np.isfinite(seed).all()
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
        return y,dict(seed_source='external_motion_prediction',target=info,iterations=len(history),converged=history[-1]['step_max_over_height']<1e-6,history=history),dict(
            valid=valid,confidence=fw,target_index=index,target_owner=owner,reverse_sample_ids=reverse_ids,reverse_valid=rv,reverse_source_index=ri,seed=seed)
