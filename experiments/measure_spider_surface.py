"""Stage-specific shape and motion measurements; no automatic visual qualification."""
from pathlib import Path
import os,sys,json,numpy as np
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(Path(__file__).resolve().parents[1]/'experiments/out/spider_walk')));stage=sys.argv[1];O=P/stage
if stage=='recovery':a=np.load(O/'aligned.npz')
else:a=np.load(O/('candidate.npz' if stage=='dense' else 'evaluated.npz'))
v=a['vertices'];f=a['faces'];e=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);base=np.linalg.norm(v[0,e[:,0]]-v[0,e[:,1]],axis=-1);good=base>1e-7;e=e[good];base=base[good];ratios=np.linalg.norm(v[:,e[:,0]]-v[:,e[:,1]],axis=-1)/base;span=np.ptp(v[0],axis=0).max();c=v.mean(1)
report=dict(stage=stage,frames=len(v),vertices=v.shape[1],triangles=len(f),finite=bool(np.isfinite(v).all()),edge_ratio_p01_p99=np.quantile(ratios,[.01,.99]).tolist(),edge_ratio_max=float(ratios.max()),edges_above3_per_frame=(ratios>3).sum(1).tolist(),centroid_start_to_end_over_opening_span=((c[-1]-c[0])/span).tolist(),surface_min_z=float(v[:,:,2].min()),opening_span=float(span),limits='Edge strain diagnoses shape only. Mean surface displacement is not calibrated root travel. No gait/contact/loop acceptance implied.')
(O/'surface-metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
