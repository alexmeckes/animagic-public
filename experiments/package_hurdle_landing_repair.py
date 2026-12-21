"""Scope the coupled repair to the reviewed post-landing interval.

No solver rerun: retain repaired poses only after the source-reviewed landing.
This removes unintended edits during the earlier crouch and takeoff.
"""
from pathlib import Path
import json,shutil,hashlib,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer'
FIT=ROOT/'experiments/out/dog_actionmesh_hurdle_coupled_front_leg_seams'
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_landing_repair'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False);(OUT/'dense').mkdir();(OUT/'executed-scripts').mkdir()
 for n in ['original-mesh.npz','original-generated.glb','model-preflight.json','input-provenance.json','landmarks.json','regions.npz']:shutil.copy2(FIT/n,OUT/n)
 shutil.copy2(FIT/'metrics.json',OUT/'unscoped-fit-metrics.json');shutil.copy2(FIT/'protocol.json',OUT/'fit-protocol.json')
 source_review=ROOT/'experiments/out/dog_actionmesh_hurdle_shape/source-review.json';shutil.copy2(source_review,OUT/'source-review.json')
 data=np.load(BASE/'dense/candidate.npz');v=data['vertices'];y=np.load(FIT/'dense/candidate.npz')['vertices'];fps=float(data['fps']);start_seconds=2.8;first=int(np.ceil(start_seconds*fps));y[:first]=v[:first];delta=np.linalg.norm(y-v,axis=-1);changed=np.flatnonzero(delta.max(1)>1e-8);assert changed.tolist()==[20,21,22]
 np.savez_compressed(OUT/'dense/candidate.npz',vertices=y,faces=data['faces'],fps=fps);shutil.copy2(BASE/'dense/candidate.npz',OUT/'dense/unconstrained.npz')
 x=np.load(OUT/'original-mesh.npz')['vertices'];faces=data['faces'];reg=np.load(OUT/'regions.npz');H=np.ptp(x[:,2]);fe=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),1),axis=0);length=np.linalg.norm(x[fe[:,0]]-x[fe[:,1]],axis=1);fe=fe[length>1e-8];length=length[length>1e-8];paws={}
 def strain(seq,sel):return abs(np.log(np.maximum(np.linalg.norm(seq[:,fe[sel,0]]-seq[:,fe[sel,1]],axis=-1)/length[sel],1e-10)))
 for name,c,region in zip(reg['names'],reg['cores'],reg['affected']):
  old=region&(x[:,2]<.14);z=dict(centroid_error_max=float(np.linalg.norm(y[:,c].mean(1)-v[:,c].mean(1),axis=1).max()))
  for label,mask in [('old',old),('new',region)]:
   sel=mask[fe].any(1)&~c[fe].all(1);z[label]=dict(before=float(np.percentile(strain(v[changed],sel),95)),after=float(np.percentile(strain(y[changed],sel),95)))
  paws[str(name)]=z
 protected=~reg['affected'].any(0);prior=json.loads((FIT/'metrics.json').read_text());gates=dict(centroids=all(z['centroid_error_max']<1e-8 for z in paws.values()),protected=bool(np.array_equal(v[:,protected],y[:,protected])),opening=bool(np.array_equal(v[0],y[0])),earlier_action=bool(np.array_equal(v[:first],y[:first])),old_collar=all(z['old']['after']<=z['old']['before']*1.25+.02 for z in paws.values()),new_collar=all(z['new']['after']<=z['new']['before']*1.25+.02 for z in paws.values()),displacement=float(delta.max()/H)<=.08,solver_controls=prior['gates']['controls'])
 report=dict(technical_status='passed' if all(gates.values()) else 'failed',gates=gates,paws=paws,changed_frames=changed.tolist(),unchanged_frames=np.flatnonzero(delta.max(1)==0).tolist(),displacement_max_over_height=float(delta.max()/H),landing_angles=[prior['angles'][i] for i in changed],controls=prior['controls'])
 (OUT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
 protocol=dict(created=time.time(),motion_path='novel-motion video reconstruction',hypothesis='Keep the structurally repaired coupled foreleg result only in the source-reviewed post-landing interval; preserve preparation and takeoff exactly.',user_request='ok so fix it',scope=dict(start_seconds=start_seconds,first_native_frame=first,source='Prior source review describes front-first landing around2.8s; conservative post-landing discrete sample ceil(2.8*6).',automatic_phase_detection=False),solver='Saved coupled fit, four-hop neighborhoods plus inherited inverse-length seam springs, hard paw center and fixed outer boundary,8%height per-vertex budget.',limits=['This is a case-scoped surface-motion repair, not a bone rig or general canine joint limit.','Contact, collision and target-engine checks remain unqualified.','Source registration and phase review contain inferred anatomy and timing.'],hashes={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'dense/candidate.npz',FIT/'dense/candidate.npz',FIT/'metrics.json',source_review,Path(__file__)]})
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 for name,src in [('render_dog_jump_dense.py',BASE/'executed-scripts/render_dog_jump_dense.py'),('validate_hurdle_landing_repair.py',ROOT/'experiments/validate_hurdle_shape_transfer.py'),('review_hurdle_landing_repair.py',ROOT/'experiments/review_hurdle_coupled_front_leg.py')]:
  s=src.read_text().replace('ROOT=Path(__file__).resolve().parents[1]',f'ROOT=Path({str(ROOT)!r})')
  if name.startswith('review'):
   s=s.replace("OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_coupled_front_leg'","OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_landing_repair'")
  else:s=s.replace('dog_actionmesh_hurdle_shape_transfer','dog_actionmesh_hurdle_landing_repair')
  (OUT/'executed-scripts'/name).write_text(s)
 shutil.copy2(Path(__file__),OUT/'executed-scripts'/Path(__file__).name)
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
