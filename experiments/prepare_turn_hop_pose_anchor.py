"""Freeze one aligned frame17 constraint and all controls before inference."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import numpy as np
from scipy.spatial.transform import Rotation
from turn_hop_pose_anchor_geometry import samples, align, query_indices

R = Path(__file__).resolve().parents[1]
P = R/'experiments/out/dog_turn_hop_pose_anchor'
O = R/'experiments/out/dog_turn_hop_stage1_overlap'
D = R/'experiments/out/dog_turn_hop_direct_shapes'
B = R/'experiments/out/dog_actionmesh_turn_hop'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    P.mkdir(exist_ok=False)
    (P/'checkpoint').mkdir()
    shutil.copy2(O/'candidate-latents.pt', P/'checkpoint/motion-latents.pt')
    shutil.copy2(B/'checkpoint/anchor-native.npz', P/'checkpoint/anchor-native.npz')
    shutil.copytree(O/'candidate', P/'baseline')
    shutil.copytree(B/'input', P/'input')
    shutil.copy2(D/'independent/0017.npz', P/'checkpoint/direct17.npz')
    shutil.copy2(O/'independent/0017.npz', P/'checkpoint/temporal17.npz')
    a, b = np.load(P/'checkpoint/direct17.npz'), np.load(P/'checkpoint/temporal17.npz')
    matrix, translation, scale, rotation = align(samples(a['vertices'], a['faces']), samples(b['vertices'], b['faces']))
    v = a['vertices']@matrix+translation
    np.savez_compressed(P/'aligned17.npz', vertices=v.astype(np.float32), faces=a['faces'])
    native = v[:, [1, 2, 0]].copy()
    native[:, 2] *= -1
    features = samples(native, a['faces'], count=32768, seed=44, normals=True).astype(np.float32)
    assert np.isfinite(features).all() and np.max(abs(features[:, :3]))<1.005
    np.savez_compressed(P/'checkpoint/encoder-input.npz', features=features, query_indices=query_indices(features))
    alignment = dict(row_vector_matrix=matrix.tolist(), translation=translation.tolist(), scale=scale,
        rotation_vector_radians=Rotation.from_matrix(rotation.T).as_rotvec().tolist(),
        angle_degrees=float(np.rad2deg(Rotation.from_matrix(rotation.T).magnitude())),
        method='40-step similarity ICP, closest70% of20000 area samples, seed442, identity initialization, no reflection or multistart',
        status='Inferred coordinate prior fitted to an imperfect StageI frame; not calibrated world pose or identity proof.')
    (P/'alignment.json').write_text(json.dumps(alignment, indent=2)+'\n')
    for name, source in [('source.mp4', B/'source.mp4'), ('baseline-independent', O/'independent')]:
        (P/name).symlink_to(source, target_is_directory=source.is_dir())
    worker = R/'experiments/run_turn_hop_pose_anchor_gpu.py'
    shutil.copy2(worker, P/'worker.py')
    shutil.copy2(R/'experiments/turn_hop_pose_anchor_geometry.py', P/'turn_hop_pose_anchor_geometry.py')
    op = json.loads((O/'protocol.json').read_text())
    dp = json.loads((D/'protocol.json').read_text())
    upstream = {'actionmesh/'+k:v for k,v in op['upstream_hashes'].items()}
    upstream.update(dp['upstream_hashes'])
    frozen = [O/'candidate-latents.pt', O/'run-record.json', O/'workflow-review.json', D/'workflow-review.json', D/'independent/0017.npz', O/'independent/0017.npz', B/'source.mp4']
    pr = dict(path='Novel dog-hop video recovery; SkinTokens remains final delivery rig.',
        hypothesis='A cleaner independently reconstructed jump, aligned and encoded as known frame17, may improve neighboring StageI shapes and StageII tracking.',
        change='Insert aligned/re-encoded direct frame17 as extra StageI condition. Preserve first16 overlap latents, same windows8-23 and15-30, seeds45/46. No independent mesh17 is inserted into StageII.',
        fixed='Same source, preprocessing, weights, guidance,30 denoising steps, StageI/II stride8, opening mesh topology. No skinning, smoothing, mesh filtering or new image generation.',
        encoder='32768 area-sampled native xyz+face normals, seed44; random8192 then deterministic CPU greedy FPS2048 start0, replacing undefined upstream fps only. Float16 VAE, posterior mean, cast float32 for StageI.',
        preflight='Decode encoded aligned pose; stop before StageI if any frozen roundtrip gate fails. Numeric gate does not replace subsequent visual review.',
        roundtrip_limits=dict(p95_over_height=.025, p99_over_height=.05, max_octant_p95_over_height=.04, min_largest_component_area_fraction=.995),
        height=float(np.ptp(np.load(P/'baseline/deformations_vertices.npy')[0, :, 2])),
        controls='Exact image context, replay unchanged StageI8-23 against saved overlap latents within1e-5, preserve all known latents, replay baseline StageII within1e-5; no missing model weights.',
        review='Opposing and quarter views. Exclude supplied17 from claims of newly recovered improvement; inspect16,18,19 and ending, local paws and body continuity. All31poses for any candidate.',
        limits=['Alignment inherits errors from StageI; no independently known camera, scale, world yaw, identity, hidden limbs or contacts.', 'Independent shape conditioning may be outside temporal training distribution.', 'Static roundtrip success does not guarantee temporal token compatibility or skeletal delivery.'],
        representation='Diagnostic changing-topology readouts and raw fixed-topology meshes if preflight passes. No game export.',
        budget='One GPU session, one encoder call, at most3 StageI windows and2 StageII decodes,2100sec timeout. No sweep or silent retry.',
        stage1_windows=op['stage1_windows'][1:], context_sha256=json.loads((O/'run-record.json').read_text())['context_sha256'],
        upstream_hashes=upstream, worker_sha256=sha(worker),
        frozen_inputs={str(p.relative_to(R)):sha(p) for p in frozen})
    pr['input_hashes'] = {str(p.relative_to(P)):sha(p) for folder in ['checkpoint', 'baseline', 'input'] for p in (P/folder).rglob('*') if p.is_file()}
    pr['input_hashes'].update({n:sha(P/n) for n in ['aligned17.npz', 'alignment.json', 'turn_hop_pose_anchor_geometry.py']})
    (P/'protocol.json').write_text(json.dumps(pr, indent=2)+'\n')
    with tarfile.open(P/'input.tar.gz', 'w:gz') as tar:
        for n in ['protocol.json', 'worker.py', 'turn_hop_pose_anchor_geometry.py', 'aligned17.npz', 'alignment.json', 'checkpoint', 'baseline', 'input']:
            tar.add(P/n, arcname=n)
    print(json.dumps(alignment, indent=2))


if __name__=='__main__':
    main()
