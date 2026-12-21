"""Descriptive raw-surface diagnostics; not a motion-accuracy acceptance test."""
from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_actionmesh'
v=np.load(OUT/'output/deformations_vertices.npy');f=np.load(OUT/'output/deformations_faces.npy')
assert v.ndim==3 and v.shape[0]==31 and v.shape[-1]==3 and np.isfinite(v).all()
assert f.ndim==2 and f.shape[1]==3 and f.min()>=0 and f.max()<v.shape[1]
tri=v[:,f];area=np.linalg.norm(np.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0]),axis=-1)/2
edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[0,2]]]),axis=1),axis=0)
length=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)
ratio=length/np.maximum(length[0],1e-12)
scale=float(np.ptp(v[0],axis=0).max())
report=dict(frames=len(v),fps=8,vertices=v.shape[1],triangles=len(f),finite=True,fixed_topology=True,reference_extent=scale,per_frame=dict(degenerate_triangle_fraction=(area<scale*scale*1e-10).mean(1).tolist(),edge_length_ratio_p01=np.percentile(ratio,1,axis=1).tolist(),edge_length_ratio_p99=np.percentile(ratio,99,axis=1).tolist()),step_displacement_p95_over_extent=float(np.percentile(np.linalg.norm(np.diff(v,axis=0),axis=-1),95)/scale),limits='Descriptive topology/stretch checks only. No 3D ground truth, paw labels, floor/contact accuracy, original-rig retarget, loop, held-out cases, or engine acceptance.')
report['hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/'protocol.json',OUT/'output/deformations_vertices.npy',OUT/'output/deformations_faces.npy',OUT/'raccoon-actionmesh.glb',OUT/'comparison.mp4',OUT/'comparison-half-speed.mp4',OUT/'comparison.gif']}
(OUT/'geometry-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['hashes','per_frame']},indent=2))
