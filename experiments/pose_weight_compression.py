"""Bounded pose-fidelity compression: up to four of the eight largest influences.

Generic calibration transforms are inputs. Evaluation motion is not accepted by
this API implicitly: callers must freeze and document an independent calibration.
"""
from itertools import combinations
import numpy as np
from animagic.stages.fit import lbs


def truncate(weights, limit=4):
    ids=np.argsort(-weights,axis=1,kind='stable')[:,:limit]
    out=np.zeros_like(weights);np.put_along_axis(out,ids,np.take_along_axis(weights,ids,axis=1),axis=1)
    out/=out.sum(1,keepdims=True);out[out<1e-4]=0;out/=out.sum(1,keepdims=True)
    return out


def compress(verts, heads, weights, R, t, inverse, *, batch_size=256):
    if weights.shape!=(len(verts),len(heads)) or not np.isfinite(weights).all() or np.any(weights<0) or not np.allclose(weights.sum(1),1,atol=1e-8):raise ValueError('Expected normalized nonnegative dense weights')
    if not np.isfinite(R).all() or not np.isfinite(t).all():raise ValueError('Invalid calibration')
    groups,first=np.unique(inverse,return_index=True)
    if not np.array_equal(groups,np.arange(len(groups))):raise ValueError('Seam groups must be contiguous')
    if not np.allclose(verts,verts[first][inverse],atol=1e-12,rtol=0) or not np.allclose(weights,weights[first][inverse],atol=1e-12,rtol=0):raise ValueError('Seam group has different positions or dense weights')
    v=verts[first];w=weights[first];baseline=truncate(w);out=baseline.copy()
    target=np.stack([lbs(v,w,heads,rr,tt) for rr,tt in zip(R,t)])
    diag=max(float(np.linalg.norm(np.ptp(verts,axis=0))),1e-6);ridge=diag**2*1e-10
    kept=min(8,len(heads));supports=[c for k in range(1,min(4,kept)+1) for c in combinations(range(kept),k)]
    before=[];after=[]
    for start in range(0,len(v),batch_size):
        end=min(start+batch_size,len(v));ids=np.argsort(-w[start:end],axis=1,kind='stable')[:,:kept]
        points=np.einsum('tvkij,vkj->tvki',R[:,ids],v[start:end,None]-heads[ids])+t[:,ids]+heads[ids]
        residual=points-target[:,start:end,None]
        H=np.einsum('tvki,tvli->vkl',residual,residual,optimize=True)/len(R)
        base=np.take_along_axis(baseline[start:end],ids,axis=1)
        best=base.copy();best_error=np.einsum('vk,vkl,vl->v',best,H,best);before.extend(best_error.tolist())
        for support in supports:
            ix=np.asarray(support);G=H[:,ix[:,None],ix[None,:]]+np.eye(len(ix))*ridge
            prior=np.take_along_axis(w[start:end],ids[:,ix],axis=1)
            rhs=np.stack([np.ones_like(prior),ridge*prior],axis=-1)
            solution=np.linalg.solve(G,rhs);a,b=solution[:,:,0],solution[:,:,1]
            candidate=b+a*((1-b.sum(1))/a.sum(1))[:,None]
            valid=(candidate>=-1e-9).all(1)
            candidate=np.maximum(candidate,0);candidate[candidate<1e-4]=0
            sums=candidate.sum(1);valid &= sums>0;candidate/=np.maximum(sums[:,None],1e-20)
            small=H[:,ix[:,None],ix[None,:]]
            error=np.einsum('vk,vkl,vl->v',candidate,small,candidate)
            better=valid&(error<best_error-1e-18)
            if better.any():
                best[better]=0;best[np.ix_(better,ix)]=candidate[better];best_error[better]=error[better]
        packed=np.zeros_like(w[start:end]);np.put_along_axis(packed,ids,best,axis=1);out[start:end]=packed
        after.extend(best_error.tolist())
    if np.any((out>0).sum(1)>4) or not np.allclose(out.sum(1),1):raise ValueError('Invalid compressed output')
    return out[inverse],{'surface_vertices':len(v),'calibration_poses':len(R),'candidate_influences':kept,'supports_per_vertex':len(supports),
        'before_mean_squared_error':float(np.mean(before)),'after_mean_squared_error':float(np.mean(after)),
        'before_peak_rms_pct_diag':float(np.sqrt(max(0,max(before)))/diag*100),'after_peak_rms_pct_diag':float(np.sqrt(max(0,max(after)))/diag*100),
        'vertices_changed':int(np.any(abs(out-baseline)>1e-8,axis=1).sum()),'method':'Enumerate simplex faces with at most four of top eight influences. Tiny weight prior resolves degeneracy; accept only lower unregularized calibration error. Export cutoff included. No motion editing.'}
