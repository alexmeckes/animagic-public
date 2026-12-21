"""One sequential tracking trial, initialized only from intact frame15."""
from pathlib import Path
import sys,json,time,hashlib,shutil
import numpy as np
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from experiments.sequential_surface_tracking import SequentialTracker
P=R/'experiments/out/dog_turn_hop_sequential';B=R/'experiments/out/dog_actionmesh_turn_hop';S=R/'experiments/out/dog_turn_hop_latent_shapes';OLD=R/'experiments/out/dog_turn_hop_surface_guided'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(n,x):(P/n).write_text(json.dumps(x,indent=2)+'\n')
def main():
 P.mkdir(exist_ok=False);start=time.monotonic()
 for n,p in [('baseline',B/'output'),('spatial',S),('previous',OLD),('input',B/'input'),('source.mp4',B/'source.mp4')]:
  (P/n).symlink_to(p,target_is_directory=p.is_dir())
 params=dict(hops=4,surface_weight=.16,prediction_weight=.001,iterations=60,max_distance_over_height=.20,min_normal_dot=.3,min_component_area_fraction=.005)
 frozen=[B/'source.mp4',B/'output/deformations_vertices.npy',B/'output/deformations_faces.npy',B/'workflow-review.json',OLD/'workflow-review.json',OLD/'candidate/output/deformations_vertices.npy',S/'workflow-review.json',*sorted((S/'independent').glob('*.npz'))]
 scripts=['sequential_surface_tracking.py','fit_turn_hop_sequential.py','surface_guided_tracking.py','shape_preserving_surface.py']
 save('protocol.json',dict(path='Same original beagle turning hop; novel-motion reconstruction',hypothesis='Sequential initialization from an intact pose plus symmetric surface attraction and fixed local ownership avoids inheriting later torn vertex arrangements.',
  start_frame=15,frames_changed=list(range(16,31)),preserved_frames=list(range(16)),parameters=params,
  stage='Local CPU replacement tracking on saved spatial shapes. No new video, GPU, learned decoder inference, rig fitting or manual pose edits.',
  initialization='First source is original frame15; later sources are previous candidate output. One symmetric rigid ICP per transition then local/global surface fit. Later raw poses never initialize fitting.',
  rigid_registration='40 iterations maximum; 8000 point samples, deterministic seed442, symmetric75% trimming; single local initialization, no rotation search.',
  ownership='Each target point is assigned to nearest previous mesh vertex after rigid alignment. Freeze assignment during this transition; matches must remain within its four-hop mesh patch. This is an inferred continuity prior, not semantic identity ground truth.',
  bidirectional='Equal0.08 forward/reverse attraction. Reverse uses up to30000 spatial vertices, seed442, averages eligible matches per source vertex with confidence. Previous correspondence gates retained.',
  failure_policy='Save all bounded finite diagnostic poses even after correspondence uncertainty; flag failed regions and never treat a later continuation as qualified. No frozen-pose substitute.',
  controls='Known three-step rigid turn on actual dog, 15deg per step with translation. Middle target hides one paw region. Visible-frame RMS must stay below5% opening height and final each-paw centroid error below6%; record missing-paw coverage. This control does not establish real articulated matching.',
  review='All changed frames three views, source/raw/previous correction/sequential/independent target. Compare symmetric coverage and strain separately; reject wrong paw identity, action, torso, tail even if strain falls.',
  deformation_flags=dict(fraction_edges_over2=.05,fraction_edges_below_half=.05,fraction_triangles_below_tenth=.01),
  budget='One fixed configuration, control then15 transitions,60 fit iterations each; no parameter sweep.',
  frozen_inputs={str(p.relative_to(R)):sha(p) for p in frozen},script_hashes={n:sha(R/'experiments'/n) for n in scripts},representation='Fixed-topology recovered mesh diagnostic; no skeleton, skin, original mesh or game export'))
 (P/'scripts').mkdir()
 for n in scripts:shutil.copy2(R/'experiments'/n,P/'scripts'/n)
 raw=np.load(B/'output/deformations_vertices.npy');faces=np.load(B/'output/deformations_faces.npy');rest=raw[0].astype(float);H=float(np.ptp(rest[:,2]));masks=dict(np.load(R/'experiments/out/dog_turn_hop_shape/regions.npz'))
 solver=SequentialTracker(rest,faces,**params);previous=rest.copy();controls=[];control_arrays=[]
 for j in range(1,4):
  q=Rotation.from_euler('z',15*j,degrees=True).as_matrix();truth=rest@q.T+np.array([.02*j,.01*j,0])*H
  # Occlude only in target faces. Preserve indexing until permutation below.
  ff=faces[~masks['hind_positive_x'][faces].any(1)] if j==2 else faces
  perm=np.random.default_rng(440+j).permutation(len(truth));inverse=np.argsort(perm)
  y,record,match=solver.step(previous,truth[perm],inverse[ff])
  error=np.linalg.norm(y-truth,axis=1)/H
  paw={n:float(np.linalg.norm(y[m].mean(0)-truth[m].mean(0))/H) for n,m in masks.items() if n.startswith(('front','hind'))}
  controls.append(dict(step=j,rms_over_height=float(np.sqrt(np.mean(error**2))),paw_centroid_errors=paw,occluded_paw='hind_positive_x' if j==2 else None,occluded_region_forward_coverage=float(match['valid'][masks['hind_positive_x']].mean()),fit=record))
  control_arrays.append(dict(truth=truth,recovered=y));previous=y
 control_pass=all(x['rms_over_height']<.05 for x in controls) and max(controls[-1]['paw_centroid_errors'].values())<.06
 save('controls.json',dict(passed=control_pass,steps=controls,limits='Known rigid yaw and missing paw target, not articulated animal identity truth.'))
 np.savez_compressed(P/'controls.npz',truth=np.stack([x['truth'] for x in control_arrays]),recovered=np.stack([x['recovered'] for x in control_arrays]),faces=faces)
 assert control_pass,'Known-turn control failed; do not track animation'
 print('Controls passed:',[round(x['rms_over_height'],5) for x in controls],flush=True)
 candidate=raw.copy();(P/'matches').mkdir();(P/'candidate/output').mkdir(parents=True);rows=[]
 for i in range(16,31):
  target=np.load(S/f'independent/{i:04d}.npz');previous=candidate[i-1].astype(float)
  y,record,match=solver.step(previous,target['vertices'],target['faces'])
  assert np.max(abs(y))<5,'Unbounded geometry; stop'
  candidate[i]=y;np.savez_compressed(P/f'matches/{i:04d}.npz',**match)
  rows.append(dict(frame=i,previous_frame=i-1,previous_output_sha256=ah(candidate[i-1]),output_sha256=ah(candidate[i]),**record))
  save('run-record.json',dict(status='tracking',frames=rows,elapsed_seconds=time.monotonic()-start))
  print('frame',i,'forward',record['history'][-1]['forward_coverage'],'reverse',record['history'][-1]['reverse_coverage'],flush=True)
 np.save(P/'candidate/output/deformations_vertices.npy',candidate);np.save(P/'candidate/output/deformations_faces.npy',faces)
 assert np.array_equal(candidate[:16],raw[:16])
 assert all(sha(R/n)==h for n,h in json.loads((P/'protocol.json').read_text())['frozen_inputs'].items())
 save('run-record.json',dict(status='completed_needs_visual_review',frames=rows,elapsed_seconds=time.monotonic()-start,cloud_gpu_runs=0,frames_0_through_15_unchanged=True))
 print('Complete',flush=True)
if __name__=='__main__':main()
