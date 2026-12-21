"""Measure shape, surface fit, correspondence coverage and motion separately."""
from pathlib import Path
import json, numpy as np
from scipy.spatial import cKDTree
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_sequential'
arrays={n:np.load(path).astype(float) for n,path in {
 'raw':P/'baseline/deformations_vertices.npy',
 'previous_refinement':R/'experiments/out/dog_turn_hop_surface_guided/candidate/output/deformations_vertices.npy',
 'sequential':P/'candidate/output/deformations_vertices.npy'}.items()}
f=np.load(P/'baseline/deformations_faces.npy');rest=arrays['raw'][0];H=float(np.ptp(rest[:,2]))
e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
L=np.linalg.norm(rest[e[:,0]]-rest[e[:,1]],axis=1)
A=np.linalg.norm(np.cross(rest[f[:,1]]-rest[f[:,0]],rest[f[:,2]]-rest[f[:,0]]),axis=1)/2
masks=dict(np.load(R/'experiments/out/dog_turn_hop_shape/regions.npz'))
records=json.loads((P/'run-record.json').read_text())['frames']
def sample(v,f,seed=442):
 t=v[f];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
 rng=np.random.default_rng(seed);ids=rng.choice(len(f),20000,p=area/area.sum());uv=rng.random((20000,2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip]
 return t[ids,0]+uv[:,:1]*(t[ids,1]-t[ids,0])+uv[:,1:]*(t[ids,2]-t[ids,0])
report=dict(height=H,regions_policy='Frozen approximate opening-bbox patches from earlier repair; not semantic anatomy.',methods={},coverage={},limits='Surface discrepancy is agreement with noisy inferred geometry, not source accuracy. No collision/contact/anatomical guarantee. Last-iteration match masks describe correspondences used for the final solve.')
targets=[]
for i in range(31):
 a=np.load(P/f'spatial/independent/{i:04d}.npz');pts=sample(a['vertices'],a['faces']);targets.append((pts,cKDTree(pts)))
for name,v in arrays.items():
 regions={};lens=np.linalg.norm(v[:,e[:,0]]-v[:,e[:,1]],axis=-1)
 areas=np.linalg.norm(np.cross(v[:,f[:,1]]-v[:,f[:,0]],v[:,f[:,2]]-v[:,f[:,0]]),axis=-1)/2
 for tag,mask in masks.items():
  ee=mask[e].all(1)&(L>1e-6);ff=mask[f].all(1)&(A>1e-10);ratio=lens[:,ee]/L[ee];ar=areas[:,ff]/A[ff]
  regions[tag]=dict(rows=[dict(frame=i,edge_ratio_p95=float(np.percentile(ratio[i],95)),fraction_edges_over2=float((ratio[i]>2).mean()),fraction_edges_below_half=float((ratio[i]<.5).mean()),fraction_triangles_below_tenth=float((ar[i]<.1).mean())) for i in range(31)],
   step_p95_over_height=np.percentile(np.linalg.norm(np.diff(v[:,mask],axis=0),axis=-1)/H,95,axis=1).tolist(),centroids=v[:,mask].mean(1).tolist())
 rows=[]
 for i in range(31):
  pts=sample(v[i],f);target,tree=targets[i];d1=tree.query(pts,workers=4)[0]/H;d2=cKDTree(pts).query(target,workers=4)[0]/H
  rows.append(dict(frame=i,mesh_to_target_p95=float(np.percentile(d1,95)),target_to_mesh_p95=float(np.percentile(d2,95)),symmetric_p95=max(float(np.percentile(d1,95)),float(np.percentile(d2,95)))))
 report['methods'][name]=dict(regions=regions,surface_discrepancy=rows)
for row in records:
 i=row['frame'];m=np.load(P/f'matches/{i:04d}.npz')
 report['coverage'][str(i)]={tag:dict(accepted_fraction=float(m['valid'][mask].mean()),mean_confidence=float(m['confidence'][mask].mean())) for tag,mask in masks.items()}
delta=np.linalg.norm(arrays['sequential']-arrays['raw'],axis=-1)/H
report['candidate_correction_p95_over_height']=np.percentile(delta,95,axis=1).tolist()
assert np.array_equal(arrays['raw'][:16],arrays['sequential'][:16])
(P/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')
for i in [15,17,18,30]:
 print(i,{n:dict(surface_p95=m['surface_discrepancy'][i]['symmetric_p95'],**m['regions']['whole']['rows'][i]) for n,m in report['methods'].items()},flush=True)
