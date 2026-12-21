"""Truth is opened ONLY here, after the pixel estimator's outputs are frozen."""
import json
import numpy as np
from scipy.spatial import cKDTree
from dog_heading_tracker import OUT, CONTROL, SOURCE, sha, write
from measure_dog_rotation_control import rigid, edge_measures

heading_path=OUT/'heading.json';candidate_path=OUT/'candidate.npz'
frozen={str(p.name):sha(p) for p in [heading_path,candidate_path,OUT/'protocol.json',OUT/'calibration.json']}
heading=json.loads(heading_path.read_text());estimated=np.array(heading['relative_yaw_degrees'])
candidate=np.load(candidate_path);cv=candidate['vertices'];faces=candidate['faces'];torso=candidate['torso_mask']
base=np.load(CONTROL/'combined/aligned-recovery.npz')['vertices']
truth=np.load(CONTROL/'combined/truth.npz');tv=truth['vertices'];Q=truth['root_rotation']
yaw=np.rad2deg(np.unwrap(np.arctan2(Q[:,1,0],Q[:,0,0])));yaw-=yaw[0]
error=(estimated-yaw+180)%360-180
H=float(np.ptp(np.load(SOURCE/'original-mesh.npz')['vertices'][:,2]))
ratios,edges,length=edge_measures(base,faces)
actual=np.linalg.norm(cv[:,edges[:,0]]-cv[:,edges[:,1]],axis=-1)
baseline_lengths=np.linalg.norm(base[:,edges[:,0]]-base[:,edges[:,1]],axis=-1)
distance_invariance=float(np.max(abs(actual-baseline_lengths)))
assert distance_invariance<1e-10
reversed_points=np.einsum('fji,fvj->fvi',candidate['correction_rotation'],cv-candidate['pivot'])+candidate['pivot']
inverse_error=float(np.max(abs(reversed_points-base)));assert inverse_error<1e-10
rows=[]
for i in range(len(cv)):
 row=dict(frame=i,seconds=i/6,truth_yaw=float(yaw[i]),estimated_yaw=float(estimated[i]),signed_yaw_error=float(error[i]))
 target=tv[i]-tv[i].mean(0)
 for name,points in [('baseline',base[i]),('candidate',cv[i])]:
  centered=points-points.mean(0)
  distances=np.concatenate([cKDTree(target).query(centered)[0],cKDTree(centered).query(target)[0]])/H
  R,_=rigid(base[0,torso],points[torso])
  angle=np.rad2deg(np.arccos(np.clip((np.trace(R@Q[i].T)-1)/2,-1,1)))
  row[name]=dict(centered_symmetric_nearest_vertex_p95_over_height=float(np.percentile(distances,95)), torso_rotation_error_degrees=float(angle))
 rows.append(row)
summary=dict(
 heading_mae_degrees=float(np.mean(abs(error))),heading_max_error_degrees=float(max(abs(error))),ending_truth_degrees=float(yaw[-1]),ending_estimate_degrees=float(estimated[-1]),
 angular_velocity_error_rms_deg_per_second=float(np.sqrt(np.mean(np.diff(error)**2))*6),
 static_intervals_estimated_max_step_degrees=float(np.max(abs(np.diff(estimated)[abs(np.diff(yaw))<1e-8]))),
 angular_acceleration_error_rms_deg_per_second_squared=float(np.sqrt(np.mean(np.diff(error,n=2)**2))*36),
 baseline_mean_surface_p95_over_height=float(np.mean([r['baseline']['centered_symmetric_nearest_vertex_p95_over_height'] for r in rows])),
 candidate_mean_surface_p95_over_height=float(np.mean([r['candidate']['centered_symmetric_nearest_vertex_p95_over_height'] for r in rows])),
 ending=rows[-1],edge_length_invariance_max_absolute=distance_invariance,inverse_composition_max_coordinate_error=inverse_error,
 local_shape_policy='Rigid composition preserves all local paw/edge distortions, including existing defects; not a paw repair.',
 worst_fraction_edges_stretched_over_2x=float((ratios>2).mean(1).max()),
 candidate_camera_elevation=heading['elevation_degrees'],truth_camera_elevation=float(np.rad2deg(np.arcsin(json.loads((CONTROL/'camera.json').read_text())['direction'][2]))))
report=dict(status='measured_diagnostic_pending_visual_review',frozen_before_truth_read=frozen,summary=summary,per_frame=rows,
 metric_limits='Centered symmetric nearest-vertex distance, not exact surface or root-path/contact error; synthetic same-model/renderer control only.',
 inference_truth_separation='Estimator reads combined pixels and original static model; evaluation alone reads combined truth and camera.')
write('measurements.json',report)
assert all(sha(OUT/n)==h for n,h in frozen.items())
print(json.dumps(summary,indent=2))
