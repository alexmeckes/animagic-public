"""Comparable full-sequence geometric diagnostics, separately from export gates."""
from pathlib import Path
import sys,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.contact_recovery import RecoveryProfile,Model,resample_prior
OUT=ROOT/'experiments/out/salvage_contact_recovery'
BASE=ROOT/'runs/salvage-conditioned-tumble/concepts/natural-fall-shared-measurement-gates--side--mocapanything--one-shot'


def main():
    r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');p=RecoveryProfile.model_validate_json((OUT/'palm-only/fall-profile.json').read_text());m=Model(r,p)
    manifest=json.loads((BASE/'manifest.json').read_text());raw=manifest['stages']['decode']['outputs']['motion']
    L,root=resample_prior(r,raw,p.model_copy(update={'settled_from':None}))
    variants={'raw':(L,root)}
    refs={}
    for label,folder in [('bounded',OUT),('palm',OUT/'palm-only')]:
        if not (folder/'result.json').exists():continue
        s=json.loads((folder/'result.json').read_text());man=json.loads((Path(s['dir'])/'manifest.json').read_text())
        ref=man['stages']['recover']['outputs']['motion'];z=np.load(ref);variants[label]=(z['local'],z['position'][:,0]);refs[label]=ref
    results={}
    for name,(L,rt) in variants.items():
        with torch.no_grad():G,P,pts,V=m.evaluate(torch.tensor(L),torch.tensor(rt));uv=m.project(pts).numpy();v=V.numpy()
        rows=[dict(frame=o.frame,point=o.point,split=o.split,error_px=float(np.linalg.norm(uv[o.frame,m.point_names.index(o.point)]-o.uv))) for o in p.observations]
        supports=[]
        for c in p.supports:
            a=v[c.start:c.end+1,p.regions[c.region]]
            h=a[...,2].min(1)-p.floor_z;spread=np.quantile(a[...,2],.95,axis=1)-np.quantile(a[...,2],.05,axis=1)
            supports.append(dict(region=c.region,start=c.start,end=c.end,gap_mean=float(abs(h).mean()),gap_max=float(abs(h).max()),
                                 broadside_spread_mean=float(spread.mean()),broadside_spread_max=float(spread.max()),limit=m.flat_widths.get(c.region)))
        metrics={s:dict(count=len([o for o in rows if o['split']==s]),mean=float(np.mean([o['error_px'] for o in rows if o['split']==s])),
                          maximum=float(np.max([o['error_px'] for o in rows if o['split']==s]))) for s in ['fit','heldout']}
        results[name]=dict(source=refs.get(name,raw),image=metrics,heldout_frames={str(i):float(np.mean([o['error_px'] for o in rows if o['frame']==i])) for i in [8,38,60,105]},
            supports=supports,floor_penetration_max=float(np.maximum(p.floor_z-v[...,2],0).max()),
            final_second_peak_surface_speed=float(np.linalg.norm(np.diff(v[-25:],axis=0),axis=-1).max()*24),
            root_height_end=float(rt[-1,2]),rows=rows)
    (OUT/'comparison-metrics.json').write_text(json.dumps(dict(scope='Same120native sample times; pre-export FK/LBS diagnostics. Actual exported mesh gates are reported separately.',cases=results),indent=2)+'\n')
    print(json.dumps({k:{x:y for x,y in v.items() if x not in ['rows','supports']} for k,v in results.items()},indent=2))


if __name__=='__main__':main()
