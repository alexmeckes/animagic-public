"""Measure actual exported-curve surface against rest; do not infer physical contacts."""
from pathlib import Path
import os
import json,numpy as np
from spider_geometry import foot_regions
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(Path(__file__).resolve().parents[1]/'experiments/out/spider_walk')))
r=np.load(P/'skintokens/calibrated/reimported-rig.npz');v=r['verts_world'];f=r['faces'];a=np.load(P/'fit/reference60.npy');span=float(np.ptp(v,axis=0).max());names,masks,_=foot_regions(v,f)
e=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);base=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=-1);good=base>1e-7;e=e[good];base=base[good];ratio=np.linalg.norm(a[:,e[:,0]]-a[:,e[:,1]],axis=-1)/base
feet=np.array([a[:,m].mean(1) for m in masks]).transpose(1,0,2);loop=np.linalg.norm(a[-1]-a[0],axis=-1)/span
_,inv=np.unique(np.round(v,6),axis=0,return_inverse=True);seam=0.
for k in np.unique(inv):
 ix=np.flatnonzero(inv==k)
 if len(ix)>1:seam=max(seam,float(np.linalg.norm(a[:,ix]-a[:,ix[:1]],axis=-1).max()))
q=dict(samples=301,sample_fps=60,edge_ratio_p01_p99=np.quantile(ratio,[.01,.99]).tolist(),edge_ratio_max=float(ratio.max()),duplicate_position_seam_max=seam,loop_position_p95_over_span=float(np.quantile(loop,.95)),loop_position_max_over_span=float(loop.max()),foot_names=names,foot_center_z_ranges_over_span=(np.ptp(feet[:,:,2],axis=0)/span).tolist(),minimum_surface_z=float(a[:,:,2].min()),limitations=['Rest Z=0 is a convention, not a calibrated source floor.','Foot patches use low-height geometry; no inferred contact labels are treated as observed.','Loop endpoint displacement is measured; seamless loop and planted-foot quality are not accepted.'])
(P/'delivery/deformation-contact-loop.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps(q,indent=2))
