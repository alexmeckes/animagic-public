import json
from types import SimpleNamespace
import numpy as np
import pytest
from animagic.measurements import (MeasurementProfile, RegionRaster, summarize_visibility,
                                   load_profile, digest, check_measurements)
from animagic.camera import PinholeCamera


def profile_data():
    return dict(rig_sha256='0'*64, frames=4, fps=24, regions={'hand': [0], 'body': [1]},
                collision_pairs=[['hand', 'body']], region_provenance='test',
                observation_provenance='test', assumptions=['synthetic'])


def test_profile_rejects_invalid_coverage_timing_and_evidence():
    data = profile_data()
    for patch in [dict(collision_pairs=[]), dict(regions={'hand': [0], 'body': [0]}),
                  dict(fps=float('nan')), dict(substeps=1), dict(misspelled=True),
                  dict(observations=[dict(seconds=0, region='hand', uv=[1, 2], split='fit', radius_px=2)])]:
        with pytest.raises(ValueError):
            MeasurementProfile.model_validate(data | patch)


def test_rig_camera_and_source_bytes_are_bound(tmp_path):
    rig = tmp_path/'rig'; rig.write_bytes(b'rig')
    source = tmp_path/'source'; source.write_bytes(b'source')
    data = profile_data() | dict(rig_sha256=digest(rig), source=dict(path='source', sha256=digest(source)))
    path = tmp_path/'profile.json'; path.write_text(json.dumps(data))
    mesh = SimpleNamespace(faces=np.array([[0, 1, 2], [3, 4, 5]]))
    load_profile(path, rig, mesh, 4, 24, source)
    with pytest.raises(ValueError, match='timing'):
        load_profile(path, rig, mesh, 5, 24, source)
    unrelated = tmp_path/'other'; unrelated.write_bytes(b'other')
    with pytest.raises(ValueError, match='different source'):
        load_profile(path, rig, mesh, 4, 24, unrelated)
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        load_profile(path, rig, mesh, 4, 24, source)


def test_full_body_depth_occludes_a_hand_and_reports_no_center():
    camera = PinholeCamera(np.eye(3), np.zeros(3), 32, 32, 32, 64, 64)
    # Same projected footprint, opaque unlabelled body in front of hand.
    v = np.array([[-.5,-.5,-1], [.5,-.5,-1], [0,.5,-1],
                  [-1,-1,-2], [1,-1,-2], [0,1,-2]])
    raster = RegionRaster(np.array([[0,1,2], [3,4,5]]), {'hand': [1]}, camera, scale=1)
    assert raster.centers(v)['hand'] == dict(pixels=0, uv=None)
    v[:3, 0] += 10
    hand = raster.centers(v)['hand']
    assert hand['pixels'] > 0 and hand['uv'] is not None


def test_coverage_loss_cannot_improve_a_gate_by_dropping_hard_observations():
    rows = [dict(region='hand', split='fit', error_px=1., baseline_error_px=2., passed=True),
            dict(region='hand', split='heldout', error_px=2., baseline_error_px=3., passed=True),
            dict(region='hand', split='heldout', error_px=None, baseline_error_px=100., passed=False)]
    result = summarize_visibility(rows, ['hand', 'hidden'])
    assert not result['passed']
    group = result['groups']['hand/heldout']
    assert group['observations'] == 2 and group['missing'] == group['newly_missing'] == 1
    assert group['common_baseline_mean_px'] == 3 and group['common_candidate_mean_px'] == 2
    assert result['groups']['hidden/heldout']['status'] == 'unavailable'
    assert result['groups']['hidden/heldout']['mean_error_px'] is None


def test_common_visible_regression_rejects_even_inside_absolute_tolerance():
    rows = [dict(region='hand', split=s, error_px=2., baseline_error_px=1., passed=True)
            for s in ('fit', 'heldout')]
    assert not summarize_visibility(rows, ['hand'])['passed']
    for r in rows:
        r['baseline_error_px'] = None
    assert summarize_visibility(rows, ['hand'])['passed']
    assert not summarize_visibility(rows[:1], ['hand'])['passed']


def test_missing_measurement_contract_fails_both_gates(tmp_path):
    result = check_measurements(None, 'missing-rig', None, 'missing-cache', None, tmp_path, frames=4, fps=24)
    assert result['status'] == 'needs_review'
    assert set(result['checks']) == {'surface_intersections', 'source_surface_visibility'}
    assert all(not c['passed'] for c in result['checks'].values())
