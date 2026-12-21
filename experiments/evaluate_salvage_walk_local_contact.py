"""Evaluate local-contact walk repair, including missing/common observations."""
import json
import numpy as np
from experiments.salvage_walk_local_contact import OUT,WalkControl
from experiments.salvage_arm_local_contact import dense
from experiments.salvage_walk_posture_fit import vertices
from experiments.salvage_goofy_fall import dump

c=WalkControl();name='candidate'if(OUT/'candidate.npz').exists()else'rejected';obs=json.loads((OUT/'observations.json').read_text());meshes={};outputs={};visibility={};cache={};dom=c.dom
edges=np.unique(np.sort(np.concatenate([c.r.faces[:,[0,1]],c.r.faces[:,[1,2]],c.r.faces[:,[2,0]]]),axis=1),axis=0);rest=np.linalg.norm(c.r.verts_arm[edges[:,0]]-c.r.verts_arm[edges[:,1]],axis=-1);keep=rest>1e-5;edges,rest=edges[keep],rest[keep]
for variant in ['baseline',name]:
 z=dict(np.load(OUT/(variant+'.npz')));V=vertices(c.r,z);vis,areas=c.raster.centers(V);visibility[variant]=(vis,areas)
 rows=[]
 for o in obs:
  t,s=o['frame'],o['side'];rows.append(dict(**o,visible_pixels=int(areas[t,s]),error_px=float(np.linalg.norm(vis[t,s]-o['uv']))if areas[t,s]>0 else None))
 stats={}
 for side in [0,1]:
  for split in ['fit','heldout']:
   rr=[o for o in rows if o['side']==side and o['split']==split];ee=[o['error_px']for o in rr if o['error_px']is not None]
   stats[f'{side}_{split}']=dict(n=len(rr),missing=len(rr)-len(ee),mean_px=float(np.mean(ee))if ee else None,max_px=float(max(ee))if ee else None)
 dd=dense(c,z['R'],z['position']);cache[variant+'_R']=dd['R'];cache[variant+'_P']=dd['position'];vv=vertices(c.r,dd);meshes[variant]=vv
 strain=np.linalg.norm(vv[:,edges[:,0]]-vv[:,edges[:,1]],axis=-1)/rest
 outputs[variant]=dict(source=stats,visible_frames=(areas>0).sum(0).tolist(),rows=rows,edge_ratio=dict(min=float(strain.min()),max=float(strain.max()),p99=float(np.percentile(strain,99))))
common={}
a,aa=visibility['baseline'];b,bb=visibility[name]
for side in [0,1]:
 for split in ['fit','heldout']:
  oo=[o for o in obs if o['side']==side and o['split']==split];both=[o for o in oo if aa[o['frame'],side]>0 and bb[o['frame'],side]>0]
  err=lambda v:[float(np.linalg.norm(v[o['frame'],side]-o['uv']))for o in both]
  common[f'{side}_{split}']=dict(n=len(both),baseline_mean=float(np.mean(err(a)))if both else None,output_mean=float(np.mean(err(b)))if both else None,
   newly_missing=sum(aa[o['frame'],side]>0 and bb[o['frame'],side]==0 for o in oo))
  common[f'{side}_{split}']['newly_missing']=int(common[f'{side}_{split}']['newly_missing'])
checks=dict(head_surface_error=float(abs(meshes[name][:,dom==17]-meshes['baseline'][:,dom==17]).max()),boot_surface_error=float(abs(meshes[name][:,np.isin(dom,[3,4,7,8])]-meshes['baseline'][:,np.isin(dom,[3,4,7,8])]).max()))
assert max(checks.values())==0
for variant in ['baseline',name]:
 G,P=cache[variant+'_R'],cache[variant+'_P'];err=max(float(abs(np.linalg.norm(P[:,j]-P[:,p],axis=-1)-np.linalg.norm(c.r.heads[j]-c.r.heads[p])).max())for j,p in enumerate(c.r.parents)if p>=0)
 assert err<1e-10
 outputs[variant]['bone_length_max_error']=err
np.savez_compressed(OUT/'dense-motion.npz',times=np.linspace(0,63,253),**cache)
dump(OUT/'metrics.json',dict(output=name,variants=outputs,common_visible=common,preservation=checks))
print(json.dumps(dict(output=name,source={k:v['source']for k,v in outputs.items()},common=common,checks=checks),indent=2))
