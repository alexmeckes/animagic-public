"""Record corrections separately from shape improvement; no source3D claim."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'experiments/out/dog_actionmesh_hurdle_shape'
a=np.load(p/'baseline/output/deformations_vertices.npy');b=np.load(p/'shape/output/deformations_vertices.npy');h=float(np.ptp(a[0,:,2]));m=json.loads((p/'measurements.json').read_text());masks=dict(np.load(p/'baseline-regions.npz'));regions={}
for name,mask in masks.items():
 ca=a[:,mask].mean(1);cb=b[:,mask].mean(1);disp=np.linalg.norm(cb-ca,axis=1)/h;ra=np.ptp(ca,axis=0);rb=np.ptp(cb,axis=0)
 regions[name]=dict(centroid_displacement_p95_over_height=float(np.percentile(disp,95)),centroid_displacement_max_over_height=float(disp.max()),xyz_excursion_before=ra.tolist(),xyz_excursion_after=rb.tolist(),xyz_excursion_ratio=np.divide(rb,ra,out=np.zeros(3),where=ra>1e-8).tolist())
 d=m['cases']['baseline']['rear']['regions'][name]['frames'];c=m['cases']['shape']['rear']['regions'][name]['frames'];regions[name]['mean_frame_strain_reduction']=float(1-np.mean([q['edge_log_strain_p95'] for q in c[1:]])/np.mean([q['edge_log_strain_p95'] for q in d[1:]]))
delta=np.linalg.norm(b-a,axis=-1)/h
r=dict(rest_height=h,displacement_over_height=dict(median=float(np.median(delta)),p95=float(np.percentile(delta,95)),maximum=float(delta.max())),regions=regions,scope='Same fixed surface regions, changes relative to rejected recovery, not source3D accuracy. Motion is not locked: soft data term permits position changes.')
(p/'motion-change.json').write_text(json.dumps(r,indent=2)+'\n')
