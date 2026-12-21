"""Validate the diagnostic's provenance, surfaces, controls and packaged playback."""
from pathlib import Path
import hashlib, json, subprocess
import numpy as np

R = Path(__file__).resolve().parents[1]
P = R / 'experiments/out/dog_turn_hop_latent_shapes'
def read(name):
    return json.loads((P / name).read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

protocol = read('protocol.json')
assert all(sha(R / n) == h for n, h in protocol['frozen_inputs'].items())
assert all(sha(P / 'checkpoint' / n) == h for n, h in protocol['checkpoint_hashes'].items())
assert sha(P / 'worker.py') == protocol['worker_sha256']
assert all(sha(P / n) == h for n, h in read('manifest.json').items())
record = read('run-record.json')
assert record['status'] == 'completed_needs_visual_review'
assert record['latents_unchanged']
assert record['stage0_generations'] == record['stage1_calls'] == record['stage2_calls'] == 0
assert [f['frame'] for f in record['frames']] == list(range(31))
assert [f['latent_sha256'] for f in record['frames']] == protocol['latent_item_hashes']
assert read('opening-control.json')['passed']
anchor = np.load(P / 'checkpoint/anchor-native.npz')
opening = np.load(P / 'opening-processed-native.npz')
assert np.array_equal(anchor['vertices'], opening['vertices'])
assert np.array_equal(anchor['faces'], opening['faces'])
counts = []
for row in record['frames']:
    path = P / f"independent/{row['frame']:04d}.npz"
    assert sha(path) == row['sha256']
    mesh = np.load(path)
    v, f = mesh['vertices'], mesh['faces']
    assert np.isfinite(v).all() and f.min() >= 0 and f.max() < len(v)
    counts.append([len(np.unique(f)), len(f)])
movies = {}
for view in ['x', 'minus_x', 'quarter']:
    path = P / f'comparison-{view}.mp4'
    result = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_read_frames,avg_frame_rate', '-of', 'json', str(path)]))
    stream = result['streams'][0]
    assert int(stream['nb_read_frames']) == 31 and stream['avg_frame_rate'] == '6/1'
    movies[view] = stream
assert read('gpu-stop.json')['status'] == 'EXITED'
result = dict(status='technical_checks_passed_visual_review_separate',
              frozen_inputs_unchanged=True, opening_vertices_and_faces_exact=True,
              latents_unchanged=True, remote_manifest_verified=True,
              independent_surface_counts=counts, movies=movies, gpu_stopped=True,
              representation='Separate meshes, changing topology; no rig, skin or engine export',
              limits='Does not qualify action fidelity, contact, anatomy or game delivery.')
(P / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'independent_surface_counts'}, indent=2))
