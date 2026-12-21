"""Assemble only the five challenge poses and compare motion/shape separately."""
from pathlib import Path
import json,numpy as np
from scipy.spatial import cKDTree
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_motion_seed';frames=list(range(15,20))
raw_full=np.load(P/'baseline/deformations_vertices.npy');faces=np.load(P/'baseline/deformations_faces.npy');rest=raw_full[0].astype(float);H=float(np.ptp(rest[:,2]))
arrays={'raw':raw_full[frames].astype(float),'rigid_seed_tracker':np.load(P/'sequential/candidate/output/deformations_vertices.npy')[frames].astype(float)}
corrected=[raw_full[15]];seeds=[raw_full[15]]
for frame in frames[1:]:
 a=np.load(P/f'steps/{frame:04d}.npz');assert np.array_equal(a['faces'],faces);corrected.append(a['vertices']);seeds.append(a['decoder_seed'])
arrays['motion_seed']=np.array(seeds);arrays['candidate']=np.array(corrected)
for name in ['motion_seed','candidate']:
 out=P/name/'output';out.mkdir(parents=True,exist_ok=False)
 np.save(out/'deformations_vertices.npy',arrays[name].astype(np.float32));np.save(out/'deformations_faces.npy',faces);np.save(out/'frame_indices.npy',frames)
masks=dict(np.load(R/'experiments/out/dog_turn_hop_shape/regions.npz'))
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
length=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
area0=np.linalg.norm(np.cross(rest[faces[:,1]]-rest[faces[:,0]],rest[faces[:,2]]-rest[faces[:,0]]),axis=1)/2
def sample(v,f):
 t=v[f];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;rng=np.random.default_rng(442)
 ids=rng.choice(len(f),20000,p=area/area.sum());uv=rng.random((20000,2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip]
 return t[ids,0]+uv[:,:1]*(t[ids,1]-t[ids,0])+uv[:,1:]*(t[ids,2]-t[ids,0])
targets=[]
for frame in frames:
 a=np.load(P/f'spatial/independent/{frame:04d}.npz');points=sample(a['vertices'],a['faces']);targets.append((points,cKDTree(points)))
result=dict(frames=frames,height=H,methods={},coverage={},seed_to_corrected={},limits='Area-weighted surface-set distance to noisy predictions is not source truth. Fixed opening-bbox patches are not reviewed anatomy. No contact/collision qualification. Masks describe matches used in last solve.')
for name,v in arrays.items():
 lens=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)
 areas=np.linalg.norm(np.cross(v[:,faces[:,1]]-v[:,faces[:,0]],v[:,faces[:,2]]-v[:,faces[:,0]]),axis=-1)/2
 regions={}
 for tag,mask in masks.items():
  ee=mask[edges].all(1)&(length>1e-6);ff=mask[faces].all(1)&(area0>1e-10);ratio=lens[:,ee]/length[ee];ar=areas[:,ff]/area0[ff]
  regions[tag]=dict(rows=[dict(frame=frame,edge_ratio_p95=float(np.percentile(ratio[j],95)),fraction_edges_over2=float((ratio[j]>2).mean()),fraction_edges_below_half=float((ratio[j]<.5).mean()),fraction_triangles_below_tenth=float((ar[j]<.1).mean())) for j,frame in enumerate(frames)],centroids=v[:,mask].mean(1).tolist(),step_p95_over_height=np.percentile(np.linalg.norm(np.diff(v[:,mask],axis=0),axis=-1)/H,95,axis=1).tolist())
 rows=[]
 for j,frame in enumerate(frames):
  p=sample(v[j],faces);target,tree=targets[j];d1=tree.query(p,workers=4)[0]/H;d2=cKDTree(p).query(target,workers=4)[0]/H
  rows.append(dict(frame=frame,mesh_to_target_p95=float(np.percentile(d1,95)),target_to_mesh_p95=float(np.percentile(d2,95)),symmetric_p95=max(float(np.percentile(d1,95)),float(np.percentile(d2,95)))))
 result['methods'][name]=dict(regions=regions,surface_discrepancy=rows)
for j,frame in enumerate(frames[1:],1):
 a=np.load(P/f'steps/{frame:04d}.npz')
 result['coverage'][str(frame)]={tag:dict(accepted_fraction=float(a['valid'][mask].mean()),mean_confidence=float(a['confidence'][mask].mean())) for tag,mask in masks.items()}
 result['seed_to_corrected'][str(frame)]={tag:float(np.percentile(np.linalg.norm(arrays['candidate'][j,mask]-arrays['motion_seed'][j,mask],axis=1)/H,95)) for tag,mask in masks.items()}
(P/'measurements.json').write_text(json.dumps(result,indent=2)+'\n')
for j,frame in enumerate(frames):print(frame,{n:dict(surface_p95=x['surface_discrepancy'][j]['symmetric_p95'],over2=x['regions']['whole']['rows'][j]['fraction_edges_over2']) for n,x in result['methods'].items()},flush=True)
