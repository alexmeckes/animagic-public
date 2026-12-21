from pathlib import Path
import sys,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.contact_recovery import RecoveryProfile,Model
OUT=ROOT/'experiments/out/salvage_opening_reference';BASE=ROOT/'experiments/out/salvage_contact_recovery'
r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');p=RecoveryProfile.model_validate_json((BASE/'fall-profile.json').read_text());m=Model(r,p);cases={};arrays={};exports={}
for name,path,stage in [('before',BASE,'recover'),('after',OUT,'opening')]:
 s=json.loads((path/'result.json').read_text());man=json.loads((Path(s['dir'])/'manifest.json').read_text());z=np.load(man['stages'][stage]['outputs']['motion']);arrays[name]=z
 with torch.no_grad():_,_,pts,V=m.evaluate(torch.tensor(z['local']),torch.tensor(z['position'][:,0]));uv=m.project(pts).numpy();v=V.numpy()
 rows=[dict(frame=o.frame,point=o.point,split=o.split,error_px=float(np.linalg.norm(uv[o.frame,m.point_names.index(o.point)]-o.uv))) for o in p.observations]
 floor=np.maximum(p.floor_z-v[...,2].min(1),0)/r.diag*100
 speed=np.linalg.norm(np.diff(v,axis=0),axis=-1).max(1)*24/r.diag*100
 accel=np.linalg.norm(np.diff(v,n=2,axis=0),axis=-1).max(1)*24**2/r.diag*100
 q=json.loads(Path(s['quality']['report']).read_text());exports[name]=np.load(Path(s['quality']['report']).parent/'glb_subframes.npz')
 cases[name]=dict(rows=rows,frame_mean_error_px={str(i):float(np.mean([o['error_px'] for o in rows if o['frame']==i])) for i in sorted({o.frame for o in p.observations})},
  heldout_mean_px=float(np.mean([o['error_px'] for o in rows if o['split']=='heldout'])),
  opening_floor_peak_pct_diag=float(floor[:9].max()),transition_floor_peak_pct_diag=float(floor[9:32].max()),
  transition_surface_speed_peak_pct_diag_per_second=float(speed[8:33].max()),transition_surface_acceleration_peak_pct_diag_per_second2=float(accel[7:33].max()),
  quality=q['artifacts']['glb']['checks'])
a,b=arrays['before'],arrays['after'];later={k:bool(np.array_equal(a[k][32:],b[k][32:])) for k in ['R','position']}
ex0,ex1=exports['before'],exports['after'];mask=ex1['sample_frames']>=33
err=np.linalg.norm(ex0['verts'][mask][:,ex0['faces']]-ex1['verts'][mask][:,ex1['faces']],axis=-1).max()
result=dict(cases=cases,later_keys_exact=later,later_export_corner_max_rig_units=float(err),
 scope='Same source samples and actual original SkinTokens rig. Frame8 heldout is reused development evidence. Dynamic transition prior may sacrifice source stepping; report regressions separately.')
(OUT/'comparison-metrics.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:{x:y for x,y in v.items() if x not in ['rows','quality']} for k,v in cases.items()},indent=2));print('later exact',later,'export max',err)
