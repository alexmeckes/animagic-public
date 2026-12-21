"""Verify frozen inputs, sequential handoff, correspondence records and media."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_sequential'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(n):return json.loads((P/n).read_text())
protocol=read('protocol.json')
assert all(sha(R/n)==h for n,h in protocol['frozen_inputs'].items())
assert all(sha(R/'experiments'/n)==h and sha(P/'scripts'/n)==h for n,h in protocol['script_hashes'].items())
regions='experiments/out/dog_turn_hop_shape/regions.npz'
assert sha(R/regions)==read('previous/validation.json')['extra_comparator_hashes'][regions]
raw=np.load(P/'baseline/deformations_vertices.npy');candidate=np.load(P/'candidate/output/deformations_vertices.npy')
faces=np.load(P/'baseline/deformations_faces.npy')
assert candidate.shape==raw.shape==(31,19829,3)
assert np.isfinite(candidate).all() and np.array_equal(candidate[:16],raw[:16])
assert np.array_equal(faces,np.load(P/'candidate/output/deformations_faces.npy'))
record=read('run-record.json');assert record['status']=='completed_needs_visual_review' and record['cloud_gpu_runs']==0
assert [r['frame'] for r in record['frames']]==list(range(16,31)) and read('controls.json')['passed']
errors=[]
for row in record['frames']:
 i=row['frame'];m=np.load(P/f'matches/{i:04d}.npz')
 assert row['previous_frame']==i-1 and ah(candidate[i-1])==row['previous_output_sha256'] and ah(candidate[i])==row['output_sha256']
 q=np.asarray(row['rigid']['rotation']);t=np.asarray(row['rigid']['translation'])
 assert np.max(abs(q@q.T-np.eye(3)))<1e-8 and abs(np.linalg.det(q)-1)<1e-8
 error=float(np.max(abs(candidate[i-1].astype(float)@q.T+t-m['seed'])))
 assert error<1e-8;errors.append(error)
 assert m['valid'].shape==(19829,) and np.isfinite(m['confidence']).all()
 assert (m['confidence'][~m['valid']]==0).all()
 assert ((m['confidence']>=0)&(m['confidence']<=1)).all()
 assert m['target_owner'].min()>=0 and m['target_owner'].max()<len(raw[0])
movies={}
for view in ['x','minus_x','quarter']:
 path=P/f'comparison-{view}.mp4'
 data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(path)]))['streams'][0]
 assert int(data['nb_read_frames'])==31 and data['avg_frame_rate']=='6/1'
 subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','null','-'],check=True)
 movies[view]=data
validation=dict(status='technical_checks_passed_visual_review_separate',frozen_inputs_unchanged=True,
 frozen_solver_hashes_match=True,original_topology_preserved=True,frames_0_through_15_identical=True,
 sequential_previous_output_hashes_match=True,rigid_seed_reconstruction_max_error=max(errors),
 finite_candidate=True,controls_passed=True,withheld_forward_matches_have_zero_target_weight=True,
 cloud_gpu_runs=0,movies=movies,converged_animation_fits=sum(r['converged'] for r in record['frames']),
 limitations='Geometric continuity and known-turn controls do not prove anatomical identity or source fidelity. No contact, collision, skeleton, skin or engine qualification.')
(P/'validation.json').write_text(json.dumps(validation,indent=2)+'\n');print(json.dumps(validation,indent=2))
