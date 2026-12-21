"""One fixed shape-preserving trial on a saved rejected ActionMesh surface."""
from pathlib import Path
import sys,json,hashlib,time,shutil
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.shape_preserving_surface import ShapeFit
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_shape';BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_decoder'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def tube():
 rings=33;sections=48;z=np.repeat(np.linspace(0,1,rings),sections);phi=np.tile(np.arange(sections)*2*np.pi/sections,rings)
 x=.07*np.cos(phi);y=.07*np.sin(phi);rest=np.column_stack([x,y,z]);faces=[]
 for j in range(rings-1):
  for k in range(sections):
   a=j*sections+k;b=j*sections+(k+1)%sections;c=a+sections;d=b+sections;faces.extend([[a,b,c],[b,d,c]])
 for j in [0,rings-1]:
  for k in range(1,sections-1):faces.append([j*sections,j*sections+k,j*sections+k+1])
 angle=1.3;theta=angle*z
 center=np.column_stack([z*0,(1-np.cos(theta))/angle,np.sin(theta)/angle]);offset=np.column_stack([x,y*np.cos(theta),-y*np.sin(theta)])
 truth=center+offset;weight=np.clip((z-.4)/.35,0,1);corrupt=center+offset*(1-.65*weight[:,None]);corrupt+=np.random.default_rng(904).normal(0,.002,corrupt.shape)*weight[:,None]
 return rest,np.array(faces),truth,corrupt,center

def main():
 OUT.mkdir(exist_ok=False);start=time.time()
 for n in ['input','input-provenance.json','image-space-trajectory.json','source-review.json','source.mp4','conditioning-review.json']:
  p=BASE/n
  if p.is_dir():shutil.copytree(p,OUT/n)
  else:shutil.copy2(p,OUT/n)
 (OUT/'baseline').mkdir();shutil.copytree(BASE/'overlap/output',OUT/'baseline/output')
 shutil.copy2(BASE/'workflow-review.json',OUT/'prior-workflow-review.json')
 v=np.load(OUT/'baseline/output/deformations_vertices.npy');f=np.load(OUT/'baseline/output/deformations_faces.npy');settings=dict(hops=4,data_weight=.03,iterations=20)
 save('protocol.json',dict(motion_path='novel-motion video reconstruction',stage='Local CPU after raw ActionMesh recovery, before original mesh transfer/SkinTokens/rig',hypothesis='Topology-connected ARAP restores local shape relative to intact opening while staying near frozen recovery; no smoothing in time.',parameters=settings,baseline=str(BASE/'overlap'),baseline_hashes={p.name:sha(p) for p in (OUT/'baseline/output').iterdir()},script_hashes={n:sha(ROOT/'experiments'/n) for n in ['shape_preserving_surface.py','run_hurdle_shape_fit.py']},controls='Rigid exact transform and independent analytic bent tube with distal radial collapse and seeded noise. Same settings fixed before both control and animal.',review='All31 both sides/quarter; source crouch, tail/paws, wholebody, displacement and all temporal boundaries. Reject visible deformation or pose regression even if strain improves.',limits=['Soft local rigidity, not a hard volume or collision constraint.','No skeleton/joints; no guarantee tail self-intersection or wrong poses are fixed.','4-hop neighborhoods depend on tessellation; no held-out animal generalization.','No GPU inference, TypeSafe calls, source generation or manual pose/skin edits.']))
 rest,faces,truth,corrupt,center=tube();control=ShapeFit(rest,faces,**settings)
 Q=Rotation.from_rotvec([.3,-.2,.4]).as_matrix();rigid=rest@Q.T+[.4,.2,-.1];fitted,_=control.fit(rigid);assert abs(fitted-rigid).max()<1e-8
 cleaned,stats=control.fit(corrupt);cleanfit,cs=control.fit(truth)
 def rms(a,b):return float(np.sqrt(np.mean(np.sum((a-b)**2,axis=1))))
 save('control.json',dict(rigid_max_error=float(abs(fitted-rigid).max()),corrupt_truth_rms=rms(corrupt,truth),repaired_truth_rms=rms(cleaned,truth),clean_input_truth_rms=rms(cleanfit,truth),tail_tip_center_shift=float(np.linalg.norm(cleanfit[-48:].mean(0)-truth[-48:].mean(0))),radial_median={n:float(np.median(np.linalg.norm(x[-48:]-center[-48:],axis=1))) for n,x in [('truth',truth),('corrupt',corrupt),('repaired',cleaned)]},fit_stats=stats,clean_fit_stats=cs,limits='Known analytic bent tube, not an animal articulation or held-out model. Clean tube is not exactly isometric under bending.'))
 np.savez(OUT/'control.npz',rest=rest,faces=faces,truth=truth,corrupt=corrupt,repaired=cleaned,cleanfit=cleanfit)
 print('Control complete',flush=True)
 solver=ShapeFit(v[0],f,**settings);np.savez(OUT/'constraint-graph.npz',edges=solver.edges,weights=solver.w)
 result=[];records=[]
 for i,target in enumerate(v):
  y,stat=solver.fit(target);assert np.isfinite(y).all()
  if i==0:assert abs(y-target).max()<1e-8;y=target.copy()
  result.append(y);records.append(dict(frame=i,**stat));print('Shape fit',i,stat,flush=True)
 output=OUT/'shape/output';output.mkdir(parents=True);np.save(output/'deformations_vertices.npy',np.asarray(result,dtype=np.float32));np.save(output/'deformations_faces.npy',f)
 save('run-record.json',dict(status='completed_needs_visual_review',elapsed_seconds=time.time()-start,frames=records,constraint_edges=len(solver.edges),gpu_runs=0,parameters=settings))
if __name__=='__main__':main()
