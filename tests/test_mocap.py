import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from animagic import mocap
from animagic.mocap_config import MocapConfig
from animagic.config import Settings
from animagic.workspace import Manifest
from test_rig_quality import clean_rig


def camera(rotation=None):
    mat = np.eye(4)
    mat[:3, :3] = np.eye(3) if rotation is None else rotation
    return {'matrix_world': mat.tolist()}


def test_reference_pairing_offsets_and_armature_transform():
    rig = clean_rig()
    arm = Rotation.from_euler('z', 37, degrees=True).as_matrix()
    rig.arm_world[:3, :3] = arm
    rig.arm_world[:3, 3] = [2, -1, 3]
    view = Rotation.from_euler('xyz', [15, 45, 90], degrees=True).as_matrix()
    reference = Rotation.from_euler('xyz', [20, -45, 90], degrees=True).as_matrix()
    z = mocap.rig_contract(rig, camera(view), camera(reference))
    np.testing.assert_allclose(z['A'], view.T@arm, atol=1e-12)
    np.testing.assert_allclose(z['ref_A'], reference.T@arm, atol=1e-12)
    # Offsets reconstruct the canonical hierarchy. They are not global heads.
    rebuilt = z['offsets'].copy()
    for j, p in enumerate(rig.parents):
        if p >= 0:
            rebuilt[j] += rebuilt[p]
    np.testing.assert_allclose(rebuilt, z['rest'])
    local = mocap.rotation6d(z['ref6'])
    pos, rot = mocap.fk(local[None], z['rest'], rig.parents)
    np.testing.assert_allclose(pos[0], z['ref'], atol=1e-12)
    np.testing.assert_allclose(z['ref_A'].T@rot[0]@z['C'], np.tile(np.eye(3), (3, 1, 1)), atol=1e-12)
    np.testing.assert_allclose(pos[0]*z['scale']@z['ref_A']+rig.heads[0], rig.heads, atol=1e-12)
    rig.arm_world[0, 0] *= 2
    with pytest.raises(ValueError, match='proper rotation'):
        mocap.rig_contract(rig, camera(), camera())


def test_batch_uses_local_offsets_and_matching_reference_memory():
    rig = clean_rig()
    # A depth-two branch makes global-versus-local offset errors observable.
    rig.parents[2] = 1
    z = mocap.rig_contract(rig, camera(), camera(Rotation.from_euler('y', 45, degrees=True).as_matrix()))
    data = mocap.batch_values(z, np.ones((3, 768), np.float32), np.ones((16, 257, 1024), np.float32),
                             np.ones((257, 1024), np.float32), np.zeros((3, 3), int), np.zeros((3, 3), int))
    np.testing.assert_allclose(data['offset_a'][2], z['rest'][2]-z['rest'][1])
    assert not np.allclose(data['offset_a'][2], z['rest'][2])
    np.testing.assert_array_equal(data['ref_position'], data['memory_pose'][0])
    np.testing.assert_array_equal(data['ref_rot6d_a'], data['memory_rot6d'][0])
    assert data['parent_a'][3] == -2 and not data['joint_mask'][3]
    assert data['ancestor_mask'][2, :3].all()
    assert not data['ancestor_mask'][0, 2]


def test_geometric_decode_preserves_lengths_root_and_bvh(tmp_path):
    rig = clean_rig()
    z = mocap.rig_contract(rig, camera(), camera())
    z['fps'] = 12.8
    np.savez(tmp_path/'rig.npz', **z)
    pos = np.repeat(z['ref'][None], 4, 0)
    pos[:, 1] *= .4  # contradiction must not shorten the exported rig
    r6 = np.repeat(z['ref6'][None], 4, 0)
    np.savez(tmp_path/'raw.npz', position=pos, rot6d=r6)
    result = mocap.decode_prediction(rig, tmp_path/'rig.npz', tmp_path/'raw.npz', tmp_path)
    motion = np.load(result['motion'])
    p = motion['position']
    np.testing.assert_allclose(p[:, 0], np.repeat(rig.heads[None, 0], 4, 0))
    np.testing.assert_allclose(np.linalg.norm(p[:, 1:]-p[:, rig.parents[1:]], axis=-1),
        np.repeat(np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]], axis=-1)[None], 4, 0), atol=1e-12)
    report = json.loads(Path(result['diagnostics']).read_text())
    assert report['status'] == 'needs_review' and report['technical_status'] == 'passed'
    assert report['unobserved_leaf_orientations'] == ['left', 'right']
    assert report['bvh_roundtrip_max'] < 1e-4
    assert Path(result['learned_bvh']).is_file()
    rig.heads[1, 0] += .01
    with pytest.raises(ValueError, match='does not match'):
        mocap.decode_prediction(rig, tmp_path/'rig.npz', tmp_path/'raw.npz', tmp_path)


def test_degenerate_rotations_and_invalid_options_fail():
    with pytest.raises(ValueError, match='Degenerate'):
        mocap.rotation6d(np.zeros((2, 6)))
    required = dict(python='python', upstream='upstream', models='models')
    with pytest.raises(ValueError, match='hinges'):
        MocapConfig(**required, decoder='anatomical')
    with pytest.raises(ValueError, match='masks'):
        MocapConfig(**required, foreground='masks')
    with pytest.raises(ValueError, match='matching cameras'):
        MocapConfig(**required, reference_image='ref.png')
    with pytest.raises(ValueError):
        MocapConfig(**required, typo=True)


def test_cache_reuses_only_identical_contract_and_unmodified_artifacts(tmp_path):
    man = Manifest(tmp_path/'manifest.json')
    calls = []
    def execute(folder):
        calls.append(folder)
        (folder/'prediction.npz').write_bytes(b'prediction')
        return {'prediction': str(folder/'prediction.npz')}
    first = mocap.cached_stage(man, tmp_path, 'predict', {'seed': 0}, execute)
    assert mocap.cached_stage(man, tmp_path, 'predict', {'seed': 0}, execute) == first
    assert len(calls) == 1
    Path(first['prediction']).write_bytes(b'corrupt')
    second = mocap.cached_stage(man, tmp_path, 'predict', {'seed': 0}, execute)
    assert len(calls) == 2 and second['directory'] != first['directory']
    assert Path(first['prediction']).read_bytes() == b'corrupt'  # history preserved
    mocap.cached_stage(man, tmp_path, 'predict', {'seed': 1}, execute)
    assert len(calls) == 3
    def fail(folder):
        (folder/'raw.npz').write_bytes(b'completed prediction')
        raise RuntimeError('export failed')
    with pytest.raises(RuntimeError):
        mocap.cached_stage(man, tmp_path, 'skeletal', {}, fail)
    assert list((tmp_path/'skeletal').glob('*/raw.npz'))
    assert list((tmp_path/'skeletal').glob('*/failure.json'))
    assert man.data['stages']['skeletal']['status'] == 'failed'


def test_failed_rig_stops_before_model_or_provider(tmp_path, monkeypatch):
    from animagic import mocap_pipeline, pipeline
    config = tmp_path/'config.json'
    config.write_text(json.dumps(dict(python='python', upstream='upstream', models='models')))
    monkeypatch.setattr(pipeline, 'character_assets', lambda *args: {})
    monkeypatch.setattr(pipeline, 'check_character_rig', lambda *args: {'status': 'needs_review', 'report': 'rig.json'})
    def forbidden(*args):
        pytest.fail('No runtime or paid work after failed rig qualification')
    monkeypatch.setattr(mocap_pipeline, 'validate_runtime', forbidden)
    with pytest.raises(RuntimeError, match='Rig qualification'):
        pipeline.run_concept(Settings(_env_file=None, mocap_config=config), 'test', 'fall', motion='mocapanything')


def test_unknown_route_and_unsupported_source_fail_before_work():
    from animagic.pipeline import run_concept
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match='Unknown motion'):
        run_concept(settings, 'test', 'fall', motion='typo')
    with pytest.raises(ValueError, match='source-video'):
        run_concept(settings, 'test', 'fall', motion='track', source_video=Path('input.mp4'))


def test_alpha_crop_reports_empty_masks_and_preserves_dark_subject():
    from animagic.remote.mocapanything_worker import crop_alpha
    rgb = np.zeros((20, 30, 3), np.uint8)
    alpha = np.zeros((20, 30), np.uint8)
    with pytest.raises(ValueError, match='Empty foreground'):
        crop_alpha(rgb, alpha)
    alpha[5:15, 10:20] = 255
    image, box = crop_alpha(rgb, alpha)
    assert box[:4] == [10, 5, 20, 15]
    assert np.array(image)[6, 6].max() == 0
    assert np.array(image)[0, 0].min() == 255


def test_route_decoder_retry_reuses_inference_and_keeps_reviews_pending(tmp_path, monkeypatch):
    from animagic import pipeline, mocap_pipeline, mocap_review
    rig = clean_rig()
    assets = {}
    for key in ('rigged', 'rig_data', 'reference', 'source_video'):
        p = tmp_path/key
        p.write_bytes(key.encode())
        assets[key] = p
    cameras = tmp_path/'cameras.json'
    cameras.write_text(json.dumps({'cameras': {'three_quarter': camera()}}))
    assets.update(images={'three_quarter': assets['reference']}, cameras_json=str(cameras))
    for name in ('upstream', 'models/dino', 'models/t5', 'models/weights'):
        (tmp_path/name).mkdir(parents=True, exist_ok=True)
    (tmp_path/'models/weights/video2pos2rot_epoch60.pt').write_bytes(b'weights')
    config_path = tmp_path/'config.json'
    config = dict(python='python', upstream='upstream', models='models', foreground='black-matted', frames=16)
    config_path.write_text(json.dumps(config))
    settings = Settings(_env_file=None, runs_dir=tmp_path/'runs', mocap_config=config_path, preview=False)
    monkeypatch.setattr(pipeline, 'character_assets', lambda *a: assets)
    monkeypatch.setattr(pipeline, 'check_character_rig', lambda *a: {'status': 'passed', 'report': 'rig-report'})
    monkeypatch.setattr(mocap_pipeline, 'load_rig', lambda *a: rig)
    monkeypatch.setattr(mocap_pipeline, 'validate_runtime', lambda *a: {'environment': 'test'})
    monkeypatch.setattr(mocap_pipeline, 'probe', lambda *a: {'fps': 24., 'duration': 5., 'n_frames': 120})
    calls = []
    def worker(config, stage, folder, **inputs):
        calls.append(stage)
        if stage == 'inputs':
            z = dict(np.load(inputs['rig_input'])); z['fps'] = 3.2
            np.savez(folder/'rig_input.npz', **z)
            (folder/'conditioning.json').write_text('{}')
            (folder/'crops').mkdir()
            (folder/'reference.png').write_bytes(b'ref')
            return dict(rig_input=str(folder/'rig_input.npz'), crops=str(folder/'crops'),
                reference=str(folder/'reference.png'), conditioning=str(folder/'conditioning.json'))
        if stage == 'features':
            (folder/'features.npz').write_bytes(b'features')
            (folder/'joints.npy').write_bytes(b'features')
            return dict(image_features=str(folder/'features.npz'), joint_features=str(folder/'joints.npy'))
        z = np.load(inputs['rig_input'])
        np.savez(folder/'raw.npz', position=np.repeat(z['ref'][None], 16, 0), rot6d=np.repeat(z['ref6'][None], 16, 0))
        return dict(raw_prediction=str(folder/'raw.npz'), device='cpu', precision='float32')
    monkeypatch.setattr(mocap, 'worker', worker)
    def skeleton(*args):
        out = args[-1]; (out/'skeleton.mp4').write_bytes(b'preview')
        return dict(skeleton_preview=str(out/'skeleton.mp4'))
    monkeypatch.setattr(mocap_review, 'skeleton_preview', skeleton)
    exports = []
    def export(settings, rigged, motion, folder, **kw):
        exports.append(folder)
        (folder/'animated.glb').write_bytes(b'candidate')
        (folder/'bake.npz').write_bytes(b'bake')
        return dict(out=str(folder/'animated.glb'), bake_npz=str(folder/'bake.npz'))
    monkeypatch.setattr(mocap_pipeline, 'export_skeletal', export)
    monkeypatch.setattr(pipeline, '_check_concept_export', lambda *a: {
        'status': 'passed', 'report': 'quality-report', 'artifacts': {}, 'approved_export': a[1].get('export')['files']})
    kwargs = dict(motion='mocapanything', source_video=assets['source_video'])
    first = pipeline.run_concept(settings, 'character', 'fall', **kwargs)
    assert calls == ['inputs', 'features', 'predict'] and len(exports) == 1
    assert first['technical_status'] == 'passed' and first['status'] == 'needs_review' and first['export'] == {}
    config['decoder'] = 'learned'
    config_path.write_text(json.dumps(config))
    second = pipeline.run_concept(settings, 'character', 'fall', **kwargs)
    assert calls == ['inputs', 'features', 'predict'] and len(exports) == 2
    assert second['candidate_export']['bvh'] != first['candidate_export']['bvh']
    assert Path(first['candidate_export']['bvh']).is_file()
    assert second['status'] == 'needs_review' and second['export'] == {}
    # An export-only retry also leaves the completed model calls untouched.
    pipeline.run_concept(settings, 'character', 'fall', from_stage='skeletal', **kwargs)
    assert calls == ['inputs', 'features', 'predict'] and len(exports) == 3
