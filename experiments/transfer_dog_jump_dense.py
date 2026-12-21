"""New animal, same frozen dense patch/edge method; explicit first-pose landmarks."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.transfer_actionmesh_dense import patches,field
OUT=ROOT/'experiments/out/dog_actionmesh_jump';DENSE=OUT/'dense'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,d):(DENSE/n).write_text(json.dumps(d,indent=2)+'\n')
def main():
 DENSE.mkdir(exist_ok=False);start=time.time();asset=np.load(OUT/'original-mesh.npz');fullx=asset['vertices'].astype(float);faces=asset['faces'];v=np.load(OUT/'output/deformations_vertices.npy');labels=json.loads((OUT/'landmarks.json').read_text());target=np.array([p['target'] for p in labels['landmarks']]);source=np.array([p['source'] for p in labels['landmarks']]);scale=float(np.sqrt(np.sum((target-target.mean(0))**2)/np.sum((source-source.mean(0))**2)));tr=target[0]-scale*source[0];donor=RBFInterpolator(target,source,kernel='thin_plate_spline',smoothing=1e-5)(fullx);np.save(DENSE/'donor-warped.npy',donor)
 _,first,inv=np.unique(np.round(fullx,6),axis=0,return_index=True,return_inverse=True);x=fullx[first];q=donor[first];f=inv[faces];faceedges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);faceedges=faceedges[faceedges[:,0]!=faceedges[:,1]];dd,nn=cKDTree(x).query(x,k=9);extra=np.column_stack([np.repeat(np.arange(len(x)),8),nn[:,1:].ravel()]);keep=(dd[:,1:].ravel()<.01)&(dd[:,1:].ravel()>1e-8);edges=np.unique(np.vstack([faceedges,np.sort(extra[keep],axis=1)]),axis=0);a,b=edges.T;rest=x[a]-x[b];length=np.linalg.norm(rest,axis=1);spring=np.maximum(1,np.minimum(1000,(.01/np.maximum(length,1e-8))**2));N=len(x);E=len(edges);lam=.25
 mapping={'front_left':(1,-1),'front_right':(-1,-1),'hind_left':(1,1),'hind_right':(-1,1)};masks=np.array([(fullx[:,0]*side>0)&(fullx[:,1]*fore>.06)&(fullx[:,2]<.06) for side,fore in mapping.values()]);assert (masks.sum(0)<=1).all() and (masks.sum(1)>10).all()
 inputs=[OUT/'original-mesh.npz',OUT/'original-dog.glb',OUT/'output/deformations_vertices.npy',OUT/'output/deformations_faces.npy',OUT/'landmarks.json',ROOT/'experiments/transfer_actionmesh_dense.py',Path(__file__)]
 save('protocol.json',dict(date='2026-09-16',hypothesis='Previously frozen dense transfer method preserves the same dog model and new jump motion without dog-specific solver tuning.',parameters=dict(patch_vertices=64,side_threshold=.03,weld_precision=6,data_weight=lam,seam_neighbors=8,seam_distance=.01,spring_weight='max(1,min(1000,(.01/rest_length)^2))',registration='Reviewed manual original/source anatomical points; thin-plate RBF query registration',scale=scale,translation=tr.tolist(),paw_regions='Four disjoint side/fore quadrants below rest Z0.06'),gates=dict(edge_strain_reduction_min=.30,paw_stride_ratio_min=.85,paw_stride_ratio_max=1.15,opening_max_error=1e-6,rigid_control_max_error=1e-6),budget='One transfer with inherited method; optional cleanup separate only after diagnosis',hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs},limits=['No rig or SkinTokens inference; landmarks only register surfaces','Source model and hidden side inferred; strain/stride not3D accuracy','No paw phase correction or temporal smoothing in this baseline']))
 ids,w,ac,ca,dist=patches(v[0],q);np.savez_compressed(DENSE/'correspondence.npz',indices=ids,weights=w,reference_center=ca,unique_first=first,original_inverse=inv,edges=edges);np.savez_compressed(DENSE/'regions.npz',names=np.array(list(mapping)),cores=masks)
 B=coo_matrix((np.r_[np.ones(E),-np.ones(E)],(np.r_[np.arange(E),np.arange(E)],np.r_[a,b])),shape=(E,N)).tocsc();solver=splu((B.T@diags(spring)@B+diags(np.full(N,lam))).tocsc())
 def solve(raw,R):return solver.solve(B.T@(spring[:,None]*np.einsum('eij,ej->ei',.5*(R[a]+R[b]),rest))+lam*raw)
 Q=Rotation.from_rotvec([.18,-.12,.08]).as_matrix();shift=np.array([.1,-.2,.3]);cr,cR,_=field(v[0]@Q.T+shift,ids,w,ac,ca,x,tr,scale);cy=solve(cr,cR);control=float(abs(cy-((x-tr)@Q.T+tr+scale*shift)).max());assert control<1e-6;ys=[];raws=[];residuals=[]
 for i,p in enumerate(v):
  raw,R,residual=field(p,ids,w,ac,ca,x,tr,scale);ys.append(solve(raw,R));raws.append(raw);residuals.append(residual);print('DENSE',i+1,'/31',flush=True)
 ys=np.array(ys);raws=np.array(raws);offset=fullx-x[inv];y=ys[:,inv]+offset;rawfull=raws[:,inv]+offset;opening=float(abs(y[0]-fullx).max());assert np.isfinite(y).all() and opening<1e-6
 for name,points in [('candidate',y),('unconstrained',rawfull)]:np.savez_compressed(DENSE/f'{name}.npz',vertices=points,faces=faces,fps=float(json.loads((OUT/'input-provenance.json').read_text())['output_fps']))
 np.savez_compressed(DENSE/'patch-residuals.npz',rms=np.array(residuals));met={}
 for name,points in [('candidate',ys),('unconstrained',raws)]:
  ratio=np.linalg.norm(points[:,faceedges[:,0]]-points[:,faceedges[:,1]],axis=-1)/np.linalg.norm(x[faceedges[:,0]]-x[faceedges[:,1]],axis=-1);strain=abs(np.log(np.maximum(ratio,1e-8)));met[name]=dict(edge_log_strain_p95=float(np.percentile(strain[1:],95)),edge_ratio_p01=float(np.percentile(ratio[1:],1)),edge_ratio_p99=float(np.percentile(ratio[1:],99)),min_z=float(points[:,:,2].min()))
 paws={}
 for name,mask in zip(mapping,masks):
  c0=rawfull[:,mask].mean(1);c1=y[:,mask].mean(1);paws[name]=dict(vertices=int(mask.sum()),range_raw=float(np.ptp(c0[:,1])),range_candidate=float(np.ptp(c1[:,1])),range_ratio=float(np.ptp(c1[:,1])/np.ptp(c0[:,1])),center_displacement_p95=float(np.percentile(np.linalg.norm(c1-c0,axis=1),95)))
 reduction=1-met['candidate']['edge_log_strain_p95']/met['unconstrained']['edge_log_strain_p95'];gates=dict(strain=reduction>=.30,stride=all(.85<=p['range_ratio']<=1.15 for p in paws.values()),opening=opening<1e-6,rigid_control=control<1e-6)
 save('metrics.json',dict(metrics=met,paws=paws,edge_strain_reduction=reduction,gates=gates,technical_status='passed' if all(gates.values()) else 'failed',opening_max_error=opening,rigid_control_max_error=control,original_vertices=len(fullx),solver_vertices=N,original_triangles=len(faces),nearest_source_anchor_mean=float(dist[:,0].mean()),elapsed_seconds=time.time()-start));print((DENSE/'metrics.json').read_text(),flush=True)
if __name__=='__main__':main()
