"""One opening-pose similarity registration, reused unchanged over the full clip."""
from pathlib import Path
import os
import json,itertools,hashlib
import numpy as np,trimesh
from scipy.spatial import cKDTree
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(Path(__file__).resolve().parents[1]/'experiments/out/spider_walk')));a=np.load(P/'original-mesh.npz');v=np.load(P/'recovery/output/deformations_vertices.npy');f=np.load(P/'recovery/output/deformations_faces.npy');rng=np.random.default_rng(918)
def sample(v,f,n):
 t=v[f];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);ids=rng.choice(len(f),n,p=area/area.sum());uv=rng.random((n,2));uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1];t=t[ids];return t[:,0]+uv[:,:1]*(t[:,1]-t[:,0])+uv[:,1:]*(t[:,2]-t[:,0])
x=sample(v[0],f,4500);y=sample(a['vertices'],a['faces'],4500);cx=x.mean(0);cy=y.mean(0);_,Ux=np.linalg.eigh(np.cov(x.T));_,Uy=np.linalg.eigh(np.cov(y.T));initial_scale=np.sqrt(np.mean(np.sum((y-cy)**2,1))/np.mean(np.sum((x-cx)**2,1)));tree=cKDTree(y);runs=[]
for perm in itertools.permutations(range(3)):
 for signs in itertools.product([-1,1],repeat=3):
  Q=Uy[:,perm]@np.diag(signs)@Ux.T
  if np.linalg.det(Q)<0:continue
  s=initial_scale;tr=cy-s*cx@Q.T
  for _ in range(35):
   z=s*x@Q.T+tr;d,ix=tree.query(z);keep=d<=np.percentile(d,88);xx=x[keep];yy=y[ix[keep]];xc=xx-xx.mean(0);yc=yy-yy.mean(0);u,sv,vt=np.linalg.svd(xc.T@yc);fix=np.eye(3);fix[2,2]=np.linalg.det(vt.T@u.T);Q=vt.T@fix@u.T;s=float(np.sum(sv*np.diag(fix))/np.sum(xc**2));tr=yy.mean(0)-s*xx.mean(0)@Q.T
  z=s*x@Q.T+tr;d1=tree.query(z)[0];d2=cKDTree(z).query(y)[0];score=float(np.mean(np.minimum(d1,.1)**2)+np.mean(np.minimum(d2,.1)**2));runs.append(dict(score=score,scale=s,rotation=Q.tolist(),translation=tr.tolist(),p95=max(float(np.percentile(d1,95)),float(np.percentile(d2,95)))))
best=min(runs,key=lambda r:r['score']);Q=np.array(best['rotation']);tr=np.array(best['translation']);aligned=best['scale']*v@Q.T+tr
np.savez_compressed(P/'recovery/aligned.npz',vertices=aligned.astype('float32'),faces=f,fps=6)
(P/'recovery/registration.json').write_text(json.dumps(dict(method='24 proper PCA axis initializations, trimmed35-iteration opening-only similarity ICP; select symmetric clipped Chamfer. A single frozen similarity for every frame; no per-frame alignment or deformation.',selected=best,candidates=runs,raw_vertices_sha256=hashlib.sha256((P/'recovery/output/deformations_vertices.npy').read_bytes()).hexdigest(),limits='Geometry-based correspondence is inferred; symmetric limbs and shape differences require visual review.'),indent=2)+'\n');print(json.dumps(best,indent=2))
