"""One frozen surface-guided tracking trial on the original rejected turning hop."""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from experiments.surface_guided_tracking import SurfaceTracker
P=R/'experiments/out/dog_turn_hop_surface_guided'
B=R/'experiments/out/dog_actionmesh_turn_hop'
S=R/'experiments/out/dog_turn_hop_latent_shapes'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(P/n).write_text(json.dumps(x,indent=2)+'\n')

def main():
 P.mkdir(exist_ok=False);start=time.monotonic()
 for n,path in [('baseline',B/'output'),('spatial',S),('input',B/'input'),('source.mp4',B/'source.mp4')]:
  (P/n).symlink_to(path,target_is_directory=path.is_dir())
 params=dict(hops=4,surface_weight=.08,prediction_weight=.001,iterations=60,max_distance_over_height=.20,min_normal_dot=.3,min_component_area_fraction=.005)
 frozen=[B/'source.mp4',B/'output/deformations_vertices.npy',B/'output/deformations_faces.npy',B/'workflow-review.json',S/'workflow-review.json',S/'protocol.json',*sorted((S/'independent').glob('*.npz'))]
 save('protocol.json',dict(path='Same original beagle turning hop, novel-motion video reconstruction',hypothesis='Explicit spatial surface targets can correct tracked vertex positions while topology-connected rigidity limits stretching.',
  stage='Local CPU refinement after frozen ActionMesh outputs; no neural decoder modifications or retraining',parameters=params,frames_changed=list(range(15,31)),preserved_frames=list(range(15)),
  initialization='Each tested frame starts from its original tracked vertices. Original frame-zero rest shape. No temporal smoothing, heading estimator, new rig or manual pose landmarks.',
  correspondence_policy='Nearest spatial vertex; reject distance >0.20 opening height, normal dot <0.3, return match outside four-hop mesh neighborhood, or target component area <0.5%. Quadratic distance confidence. No inferred semantic anatomy.',
  unmatched_policy='No target attraction. Local rigidity, proximal hold and weak original-prediction prior remain; missing limbs are not observed evidence.',
  frozen_inputs={str(p.relative_to(R)):sha(p) for p in frozen},script_hashes={n:sha(R/'experiments'/n) for n in ['surface_guided_tracking.py','fit_turn_hop_surface_guided.py','shape_preserving_surface.py']},
  budget='One fixed parameter set; known rigid-pose controls then 16-frame turn/landing fit, maximum60 iterations per pose. No GPU, source generation or parameter sweep.',
  controls='Actual-dog rigid exact input must stay exact (<1e-8 max coordinate error); deterministic corruption of known rigid dog must reduce RMS error by at least10%. Controls do not establish articulated animal correspondence.',
  review='All31 native poses from opposing sides and quarter view; source, raw and candidate. Compare independent targets too at critical jump/end. Report surface discrepancy, strain, per-patch coverage, temporal steps and action fidelity independently.',
  representation='Fixed-topology recovered mesh diagnostic, not original mesh, skeleton, skin or game asset',
  limits=['Geometry-only matching cannot guarantee left/right or front/hind identity.','Broken spatial jump targets remain unqualified.','Soft rigidity is not a hard collision, volume or no-fold guarantee.','Nearest-vertex targets have discretization error.','No calibrated camera, source3D motion, contact or engine qualification.']))
 raw=np.load(B/'output/deformations_vertices.npy');f=np.load(B/'output/deformations_faces.npy');rest=raw[0].astype(float);H=float(np.ptp(rest[:,2]))
 solver=SurfaceTracker(rest,f,**params)
 Q=Rotation.from_rotvec([.3,-.2,.4]).as_matrix();truth=rest@Q.T+[.4,.2,-.1]
 exact,st,_=solver.fit(truth,truth,f);error=float(abs(exact-truth).max());assert error<1e-8,error
 rng=np.random.default_rng(442);corrupt=truth+rng.normal(0,.015*H,truth.shape)
 repaired,rs,_=solver.fit(corrupt,truth,f)
 rms=lambda a:float(np.sqrt(np.mean(np.sum((a-truth)**2,axis=1)))/H)
 control=dict(rigid_max_coordinate_error=error,corrupt_rms_over_height=rms(corrupt),repaired_rms_over_height=rms(repaired),rigid_fit=st,corrupt_fit=rs)
 control['passed']=error<1e-8 and rms(repaired)<.9*rms(corrupt);save('controls.json',control)
 np.savez_compressed(P/'controls.npz',truth=truth,corrupt=corrupt,repaired=repaired,faces=f)
 assert control['passed'],'Known-pose control failed; do not fit animation'
 print('Controls passed',rms(corrupt),rms(repaired),flush=True)
 output=P/'candidate/output';output.mkdir(parents=True);(P/'matches').mkdir()
 candidate=raw.copy();rows=[]
 for i in range(15,31):
  a=np.load(S/f'independent/{i:04d}.npz');y,record,matches=solver.fit(raw[i],a['vertices'],a['faces'])
  candidate[i]=y;rows.append(dict(frame=i,**record));np.savez_compressed(P/f'matches/{i:04d}.npz',**matches)
  save('run-record.json',dict(status='fitting',frames=rows,elapsed_seconds=time.monotonic()-start))
  print('frame',i,'coverage',record['history'][-1]['accepted_fraction'],'surface p95',record['history'][-1]['surface_nn_p95_over_height'],flush=True)
 np.save(output/'deformations_vertices.npy',candidate);np.save(output/'deformations_faces.npy',f)
 assert np.array_equal(candidate[:15],raw[:15])
 assert all(sha(R/n)==h for n,h in json.loads((P/'protocol.json').read_text())['frozen_inputs'].items())
 save('run-record.json',dict(status='completed_needs_visual_review',frames=rows,elapsed_seconds=time.monotonic()-start,cloud_gpu_runs=0,frames_0_through_14_unchanged=True))
 print('Complete',flush=True)
if __name__=='__main__':main()
