"""Descriptive front-foot surface patch separation, not anatomical ground truth."""
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_centered'
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_foreground'

def measure(folder):
    path=folder/'output/deformations_vertices.npy';v=np.load(path);r=v[0]
    lo=r.min(0);hi=r.max(0);mid=(lo+hi)/2;height=float(hi[2]-lo[2])
    masks=[(r[:,2]<lo[2]+.2*height)&(r[:,1]<mid[1])&
           ((r[:,0]>mid[0]) if sign==1 else (r[:,0]<mid[0])) for sign in [1,-1]]
    assert min(m.sum() for m in masks)>20
    centers=np.stack([v[:,m].mean(1) for m in masks],axis=1)
    gap=abs(centers[:,0,1]-centers[:,1,1])/height
    return dict(selector='Own opening pose, front half of bboxY, lowest20percentZ, split at bbox midpointX. Fixed vertex sets across frames.',
                hash=hashlib.sha256(path.read_bytes()).hexdigest(),rest_height=height,
                vertex_counts=[int(m.sum()) for m in masks],centers=centers.tolist(),
                fore_aft_gap_over_height=gap.tolist(),prejump_mean=float(gap[7:12].mean()),
                lateral_gap_over_height=(abs(centers[:,0,0]-centers[:,1,0])/height).tolist(),
                limits='Surface patch descriptors, not joints. Own-rest selection differs with anchor mesh; source lacks calibrated3D truth. Cannot establish pose correctness alone.')

def main():
    report=dict(baseline=measure(BASE),candidate=measure(OUT),
                primary_evidence='All five pre-jump poses from both sides plus three-quarter views; compare against same-time source folded legs.')
    (OUT/'front-phase-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({name:dict(prejump_mean=value['prejump_mean'],counts=value['vertex_counts']) for name,value in report.items() if isinstance(value,dict)},indent=2))

if __name__=='__main__':main()
