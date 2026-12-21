"""Topology-agnostic comparisons; component count is not pose acceptance."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from measure_turn_hop_stage1_overlap import describe

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_turn_hop_direct_shapes'
pr=json.loads((P/'protocol.json').read_text())
H=float(np.ptp(np.load(R/'experiments/out/dog_actionmesh_turn_hop/output/deformations_vertices.npy')[0,:,2]))
rows=[]
for i in pr['frames']:
    row=dict(frame=i,seconds=i/6,methods={},disagreements={})
    samples={}
    for name,folder in [('original',P/'original-independent'),('overlap',P/'overlap-independent'),('direct',P/'independent')]:
        a=np.load(folder/f'{i:04d}.npz')
        summary,pts=describe(a['vertices'],a['faces'])
        used=np.unique(a['faces'])
        summary['bounds']=[a['vertices'][used].min(0).tolist(),a['vertices'][used].max(0).tolist()]
        summary['sample_centroid']=pts.mean(0).tolist()
        row['methods'][name]=summary
        samples[name]=pts
    for name in ['original','overlap']:
        d1=cKDTree(samples[name]).query(samples['direct'],workers=4)[0]/H
        d2=cKDTree(samples['direct']).query(samples[name],workers=4)[0]/H
        row['disagreements'][name]=dict(symmetric_nn_p95_over_opening_height=max(float(np.percentile(d1,95)),float(np.percentile(d2,95))),
            symmetric_nn_mean_over_opening_height=float((d1.mean()+d2.mean())/2))
    rows.append(row)
result=dict(rows=rows,height=H,sampling=dict(seed=442,area_weighted_samples_per_mesh=20000),
    limits=['No shared vertex IDs, cross-frame edge strain or point velocities on these shapes.',
        'Disagreement combines shape, pose, orientation and independently inferred scale; not calibrated 3D accuracy.',
        'Larger connected-component fraction or lower component count cannot approve a missing or wrongly posed leg.',
        'Mesh smoothness, source fidelity, hidden anatomy and contact remain separate visual/unknown dimensions.'])
(P/'measurements.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps([{r['frame']:{n:dict(components=m['nonzero_area_components'],largest=m['largest_component_area_fraction']) for n,m in r['methods'].items()}} for r in rows],indent=2))
