"""Report shape and motion edits independently on fixed topology and regions."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_turn_hop_shape'
arrays={n:np.load(OUT/n/'output/deformations_vertices.npy').astype(float) for n in ['baseline','shape']}
faces=np.load(OUT/'baseline/output/deformations_faces.npy');assert np.array_equal(faces,np.load(OUT/'shape/output/deformations_faces.npy'))
a,b=arrays.values();assert np.array_equal(a[0],b[0]);H=float(np.ptp(a[0,:,2]))
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
L=np.linalg.norm(a[0,edges[:,0]]-a[0,edges[:,1]],axis=1);areas0=np.linalg.norm(np.cross(a[0,faces[:,1]]-a[0,faces[:,0]],a[0,faces[:,2]]-a[0,faces[:,0]]),axis=1)/2
masks=dict(np.load(OUT/'regions.npz'));results={}
for name,v in arrays.items():
 lens=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)
 areas=np.linalg.norm(np.cross(v[:,faces[:,1]]-v[:,faces[:,0]],v[:,faces[:,2]]-v[:,faces[:,0]]),axis=-1)/2
 regions={}
 for tag,mask in masks.items():
  e=mask[edges].all(1)&(L>1e-6);t=mask[faces].all(1)&(areas0>1e-10);assert e.sum()>20 and t.sum()>20,(tag,e.sum(),t.sum())
  ratio=lens[:,e]/L[e];ar=areas[:,t]/areas0[t];centroid=v[:,mask].mean(1);steps=np.linalg.norm(np.diff(v[:,mask],axis=0),axis=-1)/H
  rows=[dict(frame=i,seconds=i/6,edge_ratio_p95=float(np.percentile(ratio[i],95)),edge_ratio_p05=float(np.percentile(ratio[i],5)),edge_log_strain_p95=float(np.percentile(abs(np.log(np.maximum(ratio[i],1e-12))),95)),fraction_edges_over2=float((ratio[i]>2).mean()),fraction_edges_below_half=float((ratio[i]<.5).mean()),fraction_triangles_below_tenth=float((ar[i]<.1).mean()),centroid=centroid[i].tolist()) for i in range(31)]
  regions[tag]=dict(vertices=int(mask.sum()),edges=int(e.sum()),triangles=int(t.sum()),rows=rows,step_p95_over_height=np.percentile(steps,95,axis=1).tolist())
 results[name]=regions
delta=np.linalg.norm(a-b,axis=-1)/H
motion={}
for tag,mask in masks.items():
 ca=a[:,mask].mean(1);cb=b[:,mask].mean(1);d=np.linalg.norm(cb-ca,axis=1)/H
 motion[tag]=dict(centroid_correction_max_over_height=float(d.max()),centroid_correction_p95_over_height=float(np.percentile(d,95)),vertex_correction_p95_over_height=float(np.percentile(delta[:,mask],95)),before_xyz_excursion=(np.ptp(ca,axis=0)/H).tolist(),after_xyz_excursion=(np.ptp(cb,axis=0)/H).tolist())
report=dict(height=H,topology_and_initial_frame_identical=True,regions=results,motion_changes=motion,whole_vertex_correction_over_height=dict(median=float(np.median(delta)),p95=float(np.percentile(delta,95)),maximum=float(delta.max()),per_frame_p95=np.percentile(delta,95,axis=1).tolist()),limits='Descriptors relative to initial recovered shape and rejected motion, not source3D truth, volume, anatomy, collision or contact certification.')
(OUT/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(ending={name:results[name]['whole']['rows'][-1] for name in arrays},correction=report['whole_vertex_correction_over_height'],paw_and_tail_corrections={n:m for n,m in motion.items() if n not in ['whole','torso_middle']}),indent=2))
