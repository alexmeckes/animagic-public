import json
from types import SimpleNamespace

import numpy as np
import pytest

from animagic import vcache
from animagic.stages import motion_quality as q


def fixture(monkeypatch, frames=30):
    rest = np.array([[0., 0., 0.], [.1, 0, 0], [0, .1, 0],
                     [1., 0, 0], [1.1, 0, 0], [1., .1, 0], [.5, 0, 1.]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    rig = SimpleNamespace(verts_world=rest, faces=faces, bone_names=['left', 'right'], objects=[])
    groups = [dict(bone=i, collision_idx=np.arange(3*i, 3*i+3), vert_idx=np.arange(3*i, 3*i+3)) for i in range(2)]
    monkeypatch.setattr(q, 'paw_groups', lambda rig: groups)
    cache = dict(verts=np.repeat(rest[None], frames, axis=0), faces=faces, up='z', fps=24.)
    return rig, cache


def test_static_valid_stop_and_scale_invariance(monkeypatch):
    rig, c = fixture(monkeypatch)
    result = q.evaluate_mesh(rig, c, playback='one-shot')
    assert result['status'] == 'passed'
    rig.verts_world *= 100
    c['verts'] *= 100
    assert q.evaluate_mesh(rig, c, playback='one-shot')['status'] == 'passed'


def test_one_bad_paw_is_not_hidden_by_other_side_or_input(monkeypatch):
    rig, c = fixture(monkeypatch)
    c['verts'][12, 4, 0] += .1
    result = q.evaluate_mesh(rig, c, playback='one-shot', baseline=c)
    assert result['status'] == 'needs_review'
    assert result['paws'][0]['checks']['edge_strain_pct']['passed']
    right = result['paws'][1]['checks']
    assert right['edge_strain_pct']['failed_frames'] == [12]
    assert right['added_edge_strain_pct']['passed']  # unchanged bad input still fails absolute check


def test_penetration_in_nonsole_vertex_is_caught(monkeypatch):
    rig, c = fixture(monkeypatch)
    c['verts'][4, 6, 2] = -.02
    assert q.evaluate_mesh(rig, c, playback='one-shot')['checks']['ground_penetration']['failed_frames'] == [4]


def test_contact_inference_does_not_filter_out_sliding_feet(monkeypatch):
    rig, c = fixture(monkeypatch)
    c['verts'][:, :, 0] += np.arange(len(c['verts']))[:, None]*.01
    result = q.evaluate_mesh(rig, c, playback='one-shot')
    assert all(not p['checks']['contact_slip_pct_diag_per_second']['passed'] for p in result['paws'])


def test_airborne_paws_are_not_required_to_be_flat(monkeypatch):
    rig, c = fixture(monkeypatch)
    c['verts'][:, :, 2] += .2
    result = q.evaluate_mesh(rig, c, playback='one-shot')
    assert all(p['support_frames'] == [] for p in result['paws'])


def test_unknown_topology_or_intent_cannot_pass(monkeypatch):
    rig, c = fixture(monkeypatch)
    assert q.evaluate_mesh(rig, c)['status'] == 'needs_review'
    c['faces'] = c['faces'][:, ::-1]
    assert not q.evaluate_mesh(rig, c, playback='one-shot')['checks']['rig_correspondence']['passed']


def test_checks_whole_loop_not_a_good_subclip(monkeypatch):
    rig, c = fixture(monkeypatch, frames=50)
    phase = np.arange(50)*2*np.pi/24
    c['verts'][:, :, 2] += (.15+.05*np.sin(phase))[:, None]
    c['verts'][-1, :, 0] += 1.
    assert not q.evaluate_mesh(rig, c, playback='loop')['checks']['playback']['passed']


def test_fps_roundoff_does_not_extend_hold(monkeypatch):
    rig, c = fixture(monkeypatch, frames=13)
    c['fps'] = 12.00000048
    assert q.evaluate_mesh(rig, c, playback='one-shot')['checks']['playback']['passed']


def test_export_gate_reimports_each_time_and_fails_closed(monkeypatch, tmp_path):
    rig, c = fixture(monkeypatch)
    monkeypatch.setattr(q, 'load_rig', lambda path: rig)
    rig_path = tmp_path/'rig.npz'; rig_path.write_bytes(b'rig')
    glb = tmp_path/'animated.glb'; glb.write_bytes(b'first')
    expected = tmp_path/'expected.npz'; vcache.save(expected, **c)
    calls = []
    def bake(settings, script, **kw):
        calls.append(kw)
        vcache.save(kw['out'], **c)
        return {'has_animation': True}
    monkeypatch.setattr(q, 'run_script', bake)
    args = (None, rig_path, {'glb': str(glb)}, tmp_path/'qa')
    kwargs = dict(frames=30, fps=24, playback='one-shot', expected=expected)
    result = q.check_export(*args, **kwargs)
    assert result['status'] == 'needs_review' and not result['approved_export']
    assert not result['artifacts']['glb']['checks']['source_surface_visibility']['passed']
    assert result['artifacts']['glb']['checks']['export_roundtrip']['passed']
    glb.write_bytes(b'second')
    c['verts'][8, 4, 2] -= .1
    failed = q.check_export(*args, **kwargs)
    assert len(calls) == 2 and failed['status'] == 'needs_review' and not failed['approved_export']
    assert result['artifacts']['glb']['sha256'] != failed['artifacts']['glb']['sha256']
    monkeypatch.setattr(q, 'run_script', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('broken export')))
    assert q.check_export(*args, **kwargs)['status'] == 'needs_review'


def test_selected_alembic_is_checked_too(monkeypatch, tmp_path):
    rig, c = fixture(monkeypatch)
    monkeypatch.setattr(q, 'load_rig', lambda path: rig)
    paths = {k: str(tmp_path/f'anim.{k}') for k in ('glb', 'abc')}
    for path in paths.values():
        from pathlib import Path
        Path(path).write_bytes(b'asset')
    rig_path = tmp_path/'rig.npz'; rig_path.write_bytes(b'rig')
    expected = tmp_path/'expected.npz'; vcache.save(expected, **c)
    def bake(settings, script, **kw):
        if kw['input'].endswith('.abc'):
            raise RuntimeError('unsupported import')
        vcache.save(kw['out'], **c)
        return {'has_animation': True}
    monkeypatch.setattr(q, 'run_script', bake)
    report = q.check_export(None, rig_path, paths, tmp_path/'qa', frames=30, fps=24, playback='one-shot', expected=expected)
    assert report['artifacts']['glb']['checks']['export_roundtrip']['passed']
    assert report['status'] == 'needs_review' and not report['approved_export']


def test_saved_concept_revokes_old_approval_before_recheck(monkeypatch, tmp_path):
    from animagic.pipeline import check_concept_motion
    from animagic.workspace import Manifest
    man = Manifest(tmp_path/'manifest.json')
    man.meta(character='raccoon', playback='one-shot')
    man.done('export', {'mode': 'skeletal', 'files': {'glb': 'candidate.glb'}})
    man.done('ik', {'frames': 30, 'fps': 24})
    (tmp_path/'summary.json').write_text(json.dumps({'status': 'passed', 'export': {'glb': 'old.glb'}}))
    def inspect(*args, **kwargs):
        pending = json.loads((tmp_path/'summary.json').read_text())
        assert pending['status'] == 'needs_review' and pending['export'] == {}
        return {'status': 'needs_review', 'approved_export': {}, 'report': 'qa/report.json', 'artifacts': {}}
    monkeypatch.setattr(q, 'check_export', inspect)
    result = check_concept_motion(SimpleNamespace(runs_dir=tmp_path), tmp_path)
    assert result['candidate_export'] == {'glb': 'candidate.glb'} and result['export'] == {}
    assert not result['playback']['validated']


def test_nonfinite_measurement_cannot_pass():
    result = q._check([0., np.nan], .1, 24)
    assert not result['passed'] and result['failed_frames'] == [1]
    json.dumps(result, allow_nan=False)


def test_fractional_fps_survives_export_reimport(monkeypatch, tmp_path):
    rig, c = fixture(monkeypatch)
    c['fps'] = 12.8
    monkeypatch.setattr(q, 'load_rig', lambda path: rig)
    rig_path = tmp_path/'rig.npz'; rig_path.write_bytes(b'rig')
    glb = tmp_path/'animated.glb'; glb.write_bytes(b'asset')
    expected = tmp_path/'expected.npz'; vcache.save(expected, **c)
    calls = []
    def bake(settings, script, **kw):
        calls.append(kw)
        vcache.save(kw['out'], **c)
        return {'has_animation': True}
    monkeypatch.setattr(q, 'run_script', bake)
    q.check_export(None, rig_path, {'glb': str(glb)}, tmp_path/'qa', frames=30, fps=12.8, expected=expected)
    assert calls[0]['fps'] == 12.8


def test_roundtrip_corner_comparison_detects_split_seam_damage():
    verts = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]])
    expected = {'verts': verts, 'faces': np.array([[0, 1, 2], [1, 3, 2]]), 'up': 'z'}
    actual = {'verts': np.concatenate([verts, verts[:, 1:2]], axis=1),
              'faces': np.array([[0, 1, 2], [4, 3, 2]]), 'up': 'z'}
    error, method = q.roundtrip_errors(actual, expected)
    np.testing.assert_array_equal(error, [0.])
    assert method.startswith('ordered_triangle_corners')
    actual['verts'][0, 4, 2] = .1
    assert q.roundtrip_errors(actual, expected)[0][0] == pytest.approx(.1)
    # Loose vertices cannot disappear from the quality comparison.
    actual['verts'] = np.concatenate([actual['verts'], verts[:, 0:1]], axis=1)
    assert q.roundtrip_errors(actual, expected)[0] is None


def test_cli_needs_review_is_nonzero_and_keeps_report(monkeypatch):
    from typer.testing import CliRunner
    from animagic.cli import app
    from animagic import pipeline
    result = {'status': 'needs_review', 'quality': {'report': 'quality/report.json'}, 'export': {}}
    monkeypatch.setattr(pipeline, 'check_concept_motion', lambda *args, **kwargs: result)
    response = CliRunner().invoke(app, ['check-motion', 'saved-concept'])
    assert response.exit_code == 2 and 'quality/report.json' in response.stdout
    monkeypatch.setattr(pipeline, 'run_concept', lambda *args, **kwargs: result)
    response = CliRunner().invoke(app, ['concept', 'raccoon', 'jump', '--playback', 'one-shot'])
    assert response.exit_code == 2 and 'needs_review' in response.stdout


def test_loop_export_with_leading_hold_cannot_pass(monkeypatch, tmp_path):
    rig, c = fixture(monkeypatch)
    monkeypatch.setattr(q, 'load_rig', lambda path: rig)
    rig_path = tmp_path/'rig.npz'; rig_path.write_bytes(b'rig')
    glb = tmp_path/'animated.glb'; glb.write_bytes(b'asset')
    expected = tmp_path/'expected.npz'; vcache.save(expected, **c)
    def bake(settings, script, **kw):
        vcache.save(kw['out'], **c)
        return {'has_animation': True, 'key_frame_range': [1, 30]}
    monkeypatch.setattr(q, 'run_script', bake)
    report = q.check_export(None, rig_path, {'glb': str(glb)}, tmp_path/'qa', frames=30, fps=24,
                            playback='loop', expected=expected)
    assert report['artifacts']['glb']['checks']['playback']['passed']
    assert not report['artifacts']['glb']['checks']['loop_time_origin']['passed']
    assert report['status'] == 'needs_review'


def test_saved_measurement_profile_is_used_on_local_recheck(monkeypatch, tmp_path):
    from animagic.pipeline import check_concept_motion
    from animagic.workspace import Manifest
    man = Manifest(tmp_path/'manifest.json')
    saved = tmp_path/'measurements.json'; saved.write_text('{}')
    man.meta(character='fixture', playback='one-shot', measurement_profile=str(saved))
    man.done('export', dict(mode='skeletal', files={'glb': 'candidate.glb'}, frames=4, fps=24))
    def inspect(*args, **kwargs):
        assert kwargs['measurement_profile'] == str(saved)
        return dict(status='needs_review', approved_export={}, report='unavailable', artifacts={})
    monkeypatch.setattr(q, 'check_export', inspect)
    result = check_concept_motion(SimpleNamespace(runs_dir=tmp_path), tmp_path)
    assert not result['export']


def test_measurement_input_change_stales_existing_workflow_review(tmp_path):
    from animagic.pipeline import _apply_workflow_summary
    from animagic.workflow import record_review
    from animagic.workspace import Manifest
    profile = tmp_path/'measurements.json'; profile.write_text('{"radius": 2}')
    rig = tmp_path/'rig.npz'; rig.write_bytes(b'rig')
    candidate = tmp_path/'candidate.glb'; candidate.write_bytes(b'mesh')
    quality = tmp_path/'quality.json'
    quality.write_text(json.dumps({'artifacts': {'glb': {'measurements': {'inputs': {str(profile): 'hash'}}}}}))
    Manifest(tmp_path/'manifest.json').meta(character='fixture')
    summary = dict(character='fixture', quality=dict(status='passed', report=str(quality)),
                   candidate_export=dict(glb=str(candidate)), export=dict(glb=str(candidate)),
                   rig_qualification=dict(status='passed'))
    _apply_workflow_summary(summary, tmp_path, rig)
    record_review(tmp_path, 'motion', 'accepted', 'test reviewer', 'Synthetic fixture')
    _apply_workflow_summary(summary, tmp_path, rig)
    assert summary['workflow']['reviews']['motion'] == 'accepted'
    profile.write_text('{"radius": 3}')
    _apply_workflow_summary(summary, tmp_path, rig)
    assert summary['workflow']['reviews']['motion'] == 'not_checked' and not summary['export']
