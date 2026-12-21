from types import SimpleNamespace

import numpy as np
import pytest

from animagic.stages.observations import evaluate_observations


def fixture():
    rig = SimpleNamespace(n_bones=5, bone_names=['body', 'near', 'near_tip', 'far', 'far_tip'],
                          parents=np.array([-1, 0, 1, 0, 3]), weights=np.eye(5),
                          verts_world=np.zeros((5, 3)))
    data = dict(tracks=np.zeros((8, 3, 2)), visibility=np.ones((8, 3)),
                vert_idx=np.array([0, 2, 4]), fps=4., observation_mask=np.ones((8, 3), bool))
    return rig, data


def test_near_side_cannot_hide_missing_far_limb_and_descendants_count():
    rig, data = fixture()
    data['observation_mask'][:, 2] = False
    report = evaluate_observations(rig, data)
    assert report['unobserved_subtrees'] == ['far', 'far_tip']
    assert report['bones'][1]['direct']['evidence'] == 'none'
    assert report['bones'][1]['subtree']['evidence'] == 'every_frame'
    assert report['bones'][3]['subtree']['longest_gap_seconds'] == 2
    assert report['explicitly_rejected_frame_points'] == 8


def test_long_gaps_include_leading_and_trailing_samples_and_nan_is_not_evidence():
    rig, data = fixture()
    data['visibility'][:, 1] = 0
    data['visibility'][2:5, 1] = 1
    data['tracks'][3, 1] = np.nan
    report = evaluate_observations(rig, data)
    region = report['bones'][1]['subtree']
    assert region['frames_with_evidence'] == 2
    assert [(g['first_frame'], g['last_frame']) for g in region['gaps']] == [(0, 1), (3, 3), (5, 7)]
    assert region['longest_gap_seconds'] == .75
    assert report['invalid_frame_points'] == 1


def test_legacy_unknown_is_not_relabelled_as_recorded_rejection():
    rig, data = fixture()
    del data['observation_mask']
    data['visibility'][:, 2] = 0
    report = evaluate_observations(rig, data)
    assert report['mask_provenance'] == 'unknown'
    assert report['explicitly_rejected_frame_points'] is None
    assert report['bones'][3]['subtree']['evidence'] == 'none'


@pytest.mark.parametrize('corruption', ['ids', 'duplicates', 'fps', 'shape', 'mask', 'missing'])
def test_invalid_inputs_rejected(corruption):
    rig, data = fixture()
    if corruption == 'ids': data['vert_idx'][0] = 10
    if corruption == 'duplicates': data['vert_idx'][0] = 2
    if corruption == 'fps': data['fps'] = 0
    if corruption == 'shape': data['visibility'] = np.ones((7, 3))
    if corruption == 'mask': data['observation_mask'] = np.ones((8, 3), float)
    if corruption == 'missing': del data['vert_idx']
    with pytest.raises(ValueError): evaluate_observations(rig, data)


def test_cli_uses_local_inspection_only(monkeypatch, tmp_path):
    from typer.testing import CliRunner
    from animagic.cli import app
    from animagic.stages import observations
    from animagic import pipeline
    monkeypatch.setattr(pipeline, 'get_backend', lambda *a: pytest.fail('cloud backend initialized'))
    monkeypatch.setattr(pipeline, 'get_provider', lambda *a: pytest.fail('video provider initialized'))
    monkeypatch.setattr(observations, 'inspect_observations', lambda *a: {'purpose': 'diagnostic_only'})
    result = CliRunner().invoke(app, ['check-observations', 'rig.npz', 'tracks.npz', '--report', str(tmp_path/'report.json')])
    assert result.exit_code == 0 and 'diagnostic_only' in result.stdout
