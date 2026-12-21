"""Surface-set divergence; never assign shared vertex identity to independent shapes."""
from pathlib import Path
import json,numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_latent_shapes'
raw=np.load(P/'baseline/deformations_vertices.npy');rf=np.load(P/'baseline/deformations_faces.npy');H=float(np.ptp(raw[0,:,2]));rng=np.random.default_rng(442)
def describe(v,f):
 extracted_vertices=len(v);used,inv=np.unique(f,return_inverse=True);v=v[used];f=inv.reshape(f.shape)
 tri=v[f].astype(float);area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
 e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);g=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(v),len(v))).tocsr()
 count,labels=connected_components(g,directed=False);weights=np.bincount(labels[f[:,0]],weights=area,minlength=count);weights=weights[weights>0];weights=np.sort(weights)[::-1]
 ids=rng.choice(len(f),size=20000,p=area/area.sum());uv=rng.random((20000,2));mask=uv.sum(1)>1;uv[mask]=1-uv[mask];pts=tri[ids,0]+uv[:,:1]*(tri[ids,1]-tri[ids,0])+uv[:,1:]*(tri[ids,2]-tri[ids,0])
 row=dict(extracted_vertices=extracted_vertices,surface_vertices=len(v),faces=len(f),nonzero_area_components=len(weights),largest_component_area_fraction=float(weights[0]/weights.sum()),surface_area=float(area.sum()),bounds=[v.min(0).tolist(),v.max(0).tolist()],surface_sample_centroid=pts.mean(0).tolist())
 return row,pts
rows=[]
for i in range(31):
 a=dict(np.load(P/f'independent/{i:04d}.npz'));rr,rp=describe(raw[i],rf);ir,ip=describe(a['vertices'],a['faces'])
 d1=cKDTree(rp).query(ip,workers=4)[0]/H;d2=cKDTree(ip).query(rp,workers=4)[0]/H
 row=dict(frame=i,seconds=i/6,raw=rr,independent=ir,symmetric_surface_nn_p95_over_height=max(float(np.percentile(d1,95)),float(np.percentile(d2,95))),symmetric_surface_nn_mean_over_height=float((d1.mean()+d2.mean())/2));rows.append(row);print(i,row['symmetric_surface_nn_p95_over_height'],flush=True)
(P/'measurements.json').write_text(json.dumps(dict(rows=rows,height=H,sampling=dict(seed=442,area_weighted_points_per_mesh=20000),limits='Surface-set discrepancy is not ground-truth error. Different topology; no cross-frame edge strain or vertex trajectories. Unused extraction-grid vertices are excluded; all triangles retained. Component count does not establish anatomical correctness.'),indent=2)+'\n')
