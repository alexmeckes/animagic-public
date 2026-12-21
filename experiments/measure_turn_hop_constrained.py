"""Paired strain, edits and fixed-region trajectories, not source3D accuracy."""
from pathlib import Path
import json,numpy as np
from decoder_shape_guard import ShapeGuard
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_turn_hop_constrained'
p=json.loads((OUT/'protocol.json').read_text());masks=dict(np.load(OUT/'regions.npz'))
arrays={n:np.load(OUT/n/'output/deformations_vertices.npy') for n in ['baseline','posthoc','constrained']}
f=np.load(OUT/'baseline/output/deformations_faces.npy');rest=arrays['baseline'][0];H=float(np.ptp(rest[:,2]))
g=ShapeGuard(rest,f,masks,p['anchor_gate']['thresholds']);report={}
for name,v in arrays.items():
 report[name]=dict(rows=[dict(frame=i,seconds=i/6,**g.measure(y)) for i,y in enumerate(v)],regional_centroids={tag:(v[:,mask].mean(1)/H).tolist() for tag,mask in masks.items()},regional_vertex_step_p95_over_height={tag:np.percentile(np.linalg.norm(np.diff(v[:,mask],axis=0),axis=-1)/H,95,axis=1).tolist() for tag,mask in masks.items()})
v=arrays['constrained'];n=len(v);comparisons={}
for name in ['baseline','posthoc']:
 d=np.linalg.norm(v-arrays[name][:n],axis=-1)/H
 comparisons[name]=dict(vertex_delta_p95_over_height=float(np.percentile(d,95)),vertex_delta_max_over_height=float(d.max()),per_frame_vertex_delta_p95_over_height=np.percentile(d,95,axis=1).tolist(),regional_centroid_delta_max_over_height={tag:float(np.linalg.norm(v[:,mask].mean(1)-arrays[name][:n,mask].mean(1),axis=1).max()/H) for tag,mask in masks.items()})
native=np.load(OUT/'checkpoint/anchor-native.npz');ng=ShapeGuard(native['vertices'],native['faces'],masks,p['anchor_gate']['thresholds'])
window_diagnostics={}
for branch in ['replay','constrained']:
 windows=[]
 for fp in sorted((OUT/branch/'windows').glob('*-raw.npz')):
  wi=int(fp.name[:2]);raw=np.load(fp)['vertices'];projected=np.load(fp.with_name(f'{wi:02d}-returned.npz'))['vertices'];anchor=np.load(fp.with_name(f'{wi:02d}-anchor.npz'))['vertices'];start=[0,8,15][wi]
  results={label:[dict(frame=start+i+1,**ng.measure(y)) for i,y in enumerate(values)] for label,values in [('raw',raw),('returned',projected)]}
  windows.append(dict(window=wi,anchor_frame=start,anchor=ng.measure(anchor),first_failing_frame={label:next((row['frame'] for row in rows if not row['passes']),None) for label,rows in results.items()},rows=results))
 window_diagnostics[branch]=windows
result=dict(methods=report,comparisons=comparisons,window_diagnostics=window_diagnostics,height=H,limits='Fixed opening patches are not anatomical truth. No calibrated source3D, collision, volume or contacts. Gate pass is not visual acceptance.')
(OUT/'measurements.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({name:r['rows'][-1] for name,r in report.items()},indent=2))
