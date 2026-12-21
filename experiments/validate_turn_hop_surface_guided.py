"""Provenance and playback verification; does not grant visual acceptance."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_surface_guided'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(n):return json.loads((P/n).read_text())
protocol=read('protocol.json')
assert all(sha(R/n)==h for n,h in protocol['frozen_inputs'].items())
assert all(sha(R/'experiments'/n)==h for n,h in protocol['script_hashes'].items())
raw=np.load(P/'baseline/deformations_vertices.npy');candidate=np.load(P/'candidate/output/deformations_vertices.npy')
faces=np.load(P/'baseline/deformations_faces.npy')
assert candidate.shape==raw.shape==(31,19829,3)
assert np.isfinite(candidate).all() and np.array_equal(candidate[:15],raw[:15])
assert np.array_equal(faces,np.load(P/'candidate/output/deformations_faces.npy'))
record=read('run-record.json');assert record['status']=='completed_needs_visual_review' and record['cloud_gpu_runs']==0
assert [r['frame'] for r in record['frames']]==list(range(15,31))
assert read('controls.json')['passed']
for i in range(15,31):
 m=np.load(P/f'matches/{i:04d}.npz')
 assert m['valid'].shape==(19829,) and np.isfinite(m['confidence']).all()
 assert (m['confidence'][~m['valid']]==0).all()
 assert ((m['confidence']>=0)&(m['confidence']<=1)).all()
movies={}
for view in ['x','minus_x','quarter']:
 path=P/f'comparison-{view}.mp4'
 data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(path)]))['streams'][0]
 assert int(data['nb_read_frames'])==31 and data['avg_frame_rate']=='6/1'
 subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','null','-'],check=True)
 movies[view]=data
validation=dict(status='technical_checks_passed_visual_rejected',frozen_inputs_unchanged=True,
 frozen_solver_hashes_match=True,original_topology_preserved=True,frames_0_through_14_identical=True,
 finite_candidate=True,controls_passed=True,withheld_matches_have_zero_target_weight=True,
 cloud_gpu_runs=0,movies=movies,converged_animation_fits=sum(r['converged'] for r in record['frames']),
 extra_comparator_hashes={str(p.relative_to(R)):sha(p) for p in [R/'experiments/out/dog_turn_hop_shape/shape/output/deformations_vertices.npy',R/'experiments/out/dog_turn_hop_shape/regions.npz']},
 limitations='Known-pose numeric control is not articulated correspondence validation. No contact, collision, skeleton, skin or engine qualification.')
(P/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(json.dumps(validation,indent=2))
