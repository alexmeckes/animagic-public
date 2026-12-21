"""Eight-leg opening registration and fixed local rigid-patch motion transfer."""
from pathlib import Path
import os
import sys,json,hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.interpolate import RBFInterpolator
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
from experiments.transfer_actionmesh_dense import field
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(R/'experiments/out/spider_walk')));O=P/'dense';O.mkdir(exist_ok=False);a=np.load(P/'original-mesh.npz');fullx=a['vertices'];faces=a['faces'];data=np.load(P/'recovery/aligned.npz');v=data['vertices'].astype(float);sf=data['faces'];feet=np.load(P/'foot-regions.npz');r=load_rig(P/'skintokens/calibrated/reimported-rig.npz');trunk=r.arm_to_world(r.heads[r.bone_names.index('bone_2')])
x,first,inv=np.unique(np.round(fullx,6),axis=0,return_index=True,return_inverse=True);f=inv[faces]
def graph(v,f):
 e=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);e=e[e[:,0]!=e[:,1]];length=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1);g=coo_matrix((np.r_[length,length],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(v),len(v))).tocsr();return g,e
sg,_=graph(v[0],sf);tg,edges=graph(x,f);sr=int(cKDTree(v[0]).query(trunk)[1]);tr=int(cKDTree(x).query(trunk)[1]);sd,sp=dijkstra(sg,directed=False,indices=sr,return_predecessors=True);td,tp=dijkstra(tg,directed=False,indices=tr,return_predecessors=True)
angles=np.arctan2(feet['centers'][:,1]-trunk[1],feet['centers'][:,0]-trunk[0]);sa=np.arctan2(v[0,:,1]-trunk[1],v[0,:,0]-trunk[0]);diff=np.abs(np.angle(np.exp(1j*(sa[:,None]-angles[None]))));sl=diff.argmin(1);rad=np.linalg.norm(v[0,:,:2]-trunk[:2],axis=1);stips=[];ttips=[];landmarks=[]
def path_to_tip(points,tip,root,previous):
 path=[tip]
 while path[-1]!=root:
  nxt=int(previous[path[-1]]);assert nxt>=0;path.append(nxt)
 path=np.array(path[::-1]);pts=points[path];length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))];return np.array([np.interp(np.array([.35,.55,.75,1])*length[-1],length,pts[:,i]) for i in range(3)]).T
for i,mask in enumerate(feet['masks']):
 eligible=(sl==i)&(rad>.20)&np.isfinite(sd);si=int(np.argmax(np.where(eligible,sd,-1)));ti=int(cKDTree(x).query(feet['centers'][i])[1]);stips.append(si);ttips.append(ti)
 source=path_to_tip(v[0],si,sr,sp);target=path_to_tip(x,ti,tr,tp)
 for j,(ss,tt) in enumerate(zip(source,target)):landmarks.append(dict(leg=i,fraction=[.35,.55,.75,1][j],source=ss.tolist(),target=tt.tolist()))
# A near-identity body cage prevents the limb registration from moving the torso query globally.
body=np.array([[0,y,z] for y in [-.2,0,.22] for z in [.22,.42,.58]])
S=np.vstack([[q['source'] for q in landmarks],body]);T=np.vstack([[q['target'] for q in landmarks],body]);warp=RBFInterpolator(T,S,kernel='thin_plate_spline',smoothing=1e-5);q=warp(x)
# Fixed anatomical patch IDs. Eight angular sectors are used only outside the body core.
ta=np.arctan2(x[:,1]-trunk[1],x[:,0]-trunk[0]);tl=np.abs(np.angle(np.exp(1j*(ta[:,None]-angles[None])))).argmin(1);core=np.linalg.norm(x[:,:2]-trunk[:2],axis=1)>.22
ids=np.zeros((len(x),64),int);distance=np.zeros((len(x),64))
for label in [-1,*range(8)]:
 take=np.flatnonzero(np.where(core,tl,-1)==label);eligible=np.arange(len(v[0])) if label<0 else np.flatnonzero((sl==label)|(rad<.20));d,ix=cKDTree(v[0,eligible]).query(q[take],k=64);ids[take]=eligible[ix];distance[take]=d
sigma=np.maximum(np.median(distance,axis=1),1e-5);w=np.exp(-.5*(distance/sigma[:,None])**2);w/=w.sum(1)[:,None];ref=v[0,ids];ca=np.einsum('nk,nkj->nj',w,ref);ac=ref-ca[:,None]
aa,bb=edges.T;rest=x[aa]-x[bb];length=np.linalg.norm(rest,axis=1);spring=np.maximum(1,np.minimum(1000,(.01/np.maximum(length,1e-8))**2));N=len(x);E=len(edges);B=coo_matrix((np.r_[np.ones(E),-np.ones(E)],(np.r_[np.arange(E),np.arange(E)],np.r_[aa,bb])),shape=(E,N)).tocsc();solver=splu((B.T@diags(spring)@B+diags(np.full(N,.25))).tocsc());out=[];unconstrained=[]
# Exact rigid-motion control catches registration/field/solver coordinate errors.
from scipy.spatial.transform import Rotation
control_rotation=Rotation.from_rotvec([.18,-.12,.08]).as_matrix();control_translation=np.array([.1,-.2,.3]);control_raw,control_rot,_=field(v[0]@control_rotation.T+control_translation,ids,w,ac,ca,x,np.zeros(3),1.);control_edges=np.einsum('eij,ej->ei',.5*(control_rot[aa]+control_rot[bb]),rest);control_result=solver.solve(B.T@(spring[:,None]*control_edges)+.25*control_raw);control_error=float(abs(control_result-(x@control_rotation.T+control_translation)).max());assert control_error<1e-6,control_error
for i,pose in enumerate(v):
 raw,rot,res=field(pose,ids,w,ac,ca,x,np.zeros(3),1.);desired=np.einsum('eij,ej->ei',.5*(rot[aa]+rot[bb]),rest);out.append(solver.solve(B.T@(spring[:,None]*desired)+.25*raw));unconstrained.append(raw)
ys=np.array(out);offset=fullx-x[inv];output=ys[:,inv]+offset;rawfull=np.array(unconstrained)[:,inv]+offset;assert np.isfinite(output).all() and abs(output[0]-fullx).max()<1e-6
np.savez_compressed(O/'candidate.npz',vertices=output,faces=faces,fps=6);np.savez_compressed(O/'unconstrained.npz',vertices=rawfull,faces=faces,fps=6);np.savez_compressed(O/'registration.npz',query=q,source_tips=v[0,stips],target_tips=x[ttips],source_landmarks=S,target_landmarks=T,indices=ids,weights=w)
report=dict(rigid_control_max_error=control_error,method='Frozen frame0 eight-angular-sector geodesic endpoints/path fractions + torso cage TPS query registration;64-point proper rigid local rotations;screened edge solve data_weight.25. All31 motion frames use fixed patch IDs. No temporal smoothing, per-frame alignment or rig changes.',landmarks=landmarks,source_tip_indices=stips,source_tips=v[0,stips].tolist(),target_tips=x[ttips].tolist(),opening_error=float(abs(output[0]-fullx).max()),source_patch_distance_p95=float(np.percentile(distance[:,0],95)),limits='Inferred correspondence and body cage, not ground-truth tracking. Endpoint sectors and all poses require visual review; local raw reconstruction defects remain recorded.')
(O/'protocol.json').write_text(json.dumps(report,indent=2)+'\n');print('Dense transfer saved; opening error',report['opening_error'])
