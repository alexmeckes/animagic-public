"""Verify frozen inputs, decoder control, rolling feedback and bounded media."""
from pathlib import Path
import hashlib, json, subprocess, sys
import numpy as np
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from experiments.surface_guided_tracking import target_surface
P = R / 'experiments/out/dog_turn_hop_motion_seed'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ah(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(n): return json.loads((P/n).read_text())
pr = read('protocol.json')
assert all(sha(R/n) == h for n, h in pr['frozen_inputs'].items())
assert all(sha(P/n) == h for n, h in pr['input_hashes'].items())
for n, h in pr['script_hashes'].items():
    assert sha(P/n) == h
    if n == 'experiments/__init__.py':
        assert (P/n).read_bytes() == b''  # Generated remote package marker.
    else:
        assert sha(R/n) == h
assert sha(P/'worker.py') == pr['worker_sha256'] == sha(R/'experiments/run_turn_hop_motion_seed_gpu.py')
assert all(sha(P/n) == h for n, h in read('manifest.json').items())
assert read('output-recovery.json')['status'] == 'all_manifest_files_retrieved_and_hash_verified'
assert read('gpu-stop.json')['status'] == 'EXITED'
control = read('decoder-control.json')
assert control['passed'] and control['max_coordinate_error'] <= pr['decoder_control_max_coordinate_error']
assert read('refiner-control.json')['passed']
record = read('run-record.json')
assert record['status'] == 'completed_needs_visual_review' and record['latents_unchanged']
assert [record[x] for x in ['stage0_generations', 'stage1_calls', 'stage2_calls']] == [0, 0, 4]
assert [r['frame'] for r in record['frames']] == list(range(16,20))
raw = np.load(P/'baseline/deformations_vertices.npy')
faces = np.load(P/'baseline/deformations_faces.npy')
candidate = np.load(P/'candidate/output/deformations_vertices.npy')
seeds = np.load(P/'motion_seed/output/deformations_vertices.npy')
for name, array in [('candidate', candidate), ('motion_seed', seeds)]:
    assert array.shape == (5,19829,3) and np.isfinite(array).all()
    assert np.array_equal(array[0], raw[15])
    assert np.array_equal(np.load(P/name/'output/frame_indices.npy'), np.arange(15,20))
    assert np.array_equal(np.load(P/name/'output/deformations_faces.npy'), faces)
for j, row in enumerate(record['frames'], 1):
    i = row['frame']; a = np.load(P/f'steps/{i:04d}.npz')
    assert row['previous_frame'] == i-1 and row['context_frames'] == list(range(15,31))
    assert abs(row['source_alpha'][0] - (i-16)/15) < 1e-7
    assert abs(row['target_alpha'][0][0] - (i-15)/15) < 1e-7
    assert sha(P/f'steps/{i:04d}.npz') == row['sha256']
    for x, expected, hash_key in [('previous_vertices', candidate[j-1], 'previous_output_sha256'), ('vertices', candidate[j], 'output_sha256'), ('decoder_seed', seeds[j], 'decoder_seed_sha256')]:
        assert np.array_equal(a[x], expected) and ah(expected) == row[hash_key]
    assert np.array_equal(a['faces'], faces)
    assert a['valid'].shape == (19829,) and np.isfinite(a['confidence']).all()
    assert (a['confidence'][~a['valid']] == 0).all()
    assert ((a['confidence'] >= 0) & (a['confidence'] <= 1)).all()
    target = np.load(P/f'input/spatial-{i:04d}.npz')
    points, _, _, _ = target_surface(target['vertices'], target['faces'], pr['parameters']['min_component_area_fraction'])
    distance, owners = cKDTree(seeds[j]).query(points, workers=4)
    # Equidistant ties can choose a different index; validate actual distances.
    actual = np.linalg.norm(points-seeds[j][a['target_owner']], axis=1)
    assert np.allclose(actual, distance, rtol=1e-7, atol=1e-8)
    assert row['fit']['seed_source'] == 'external_motion_prediction'
movies = {}
for view in ['x', 'minus_x', 'quarter']:
    for suffix, fps in [('', '6/1'), ('-slow', '2/1')]:
        path = P/f'comparison-{view}{suffix}.mp4'
        info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames,avg_frame_rate', '-of', 'json', str(path)]))['streams'][0]
        assert int(info['nb_read_frames']) == 5 and info['avg_frame_rate'] == fps
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True)
        movies[view+suffix] = info
regions = 'experiments/out/dog_turn_hop_shape/regions.npz'
assert sha(R/regions) == read('sequential/previous/validation.json')['extra_comparator_hashes'][regions]
validation = dict(status='technical_checks_passed_visual_review_separate', frozen_inputs_unchanged=True,
    frozen_solver_hashes_match=True, manifest_verified=True, rolling_corrected_feedback_verified=True,
    original_topology_preserved=True, frame_15_identical=True, frames=list(range(15,20)), finite_outputs=True,
    target_ownership_built_from_neural_seed=True, withheld_forward_matches_have_zero_target_weight=True,
    decoder_control=control, refiner_control=read('refiner-control.json'), stage0_generations=0, stage1_calls=0,
    stage2_calls=4, gpu_status='EXITED', converged_fits=sum(r['fit']['converged'] for r in record['frames']),
    extra_comparator_hashes={regions:sha(R/regions)}, movies=movies,
    limitations='Technical controls are not visual approval. Five poses only; dense mesh, no contacts, skin, skeleton, engine or generalization qualification.')
(P/'validation.json').write_text(json.dumps(validation, indent=2)+'\n')
print(json.dumps(validation, indent=2))
