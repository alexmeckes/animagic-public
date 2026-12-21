import json
from pathlib import Path

import numpy as np
import pytest

from animagic.config import Settings
from animagic.rig import RigData
from animagic.stages import rig_quality as q


def clean_rig():
    ring = np.column_stack((np.cos(np.arange(6)*np.pi/3)*.05, np.sin(np.arange(6)*np.pi/3)*.05, np.zeros(6)))
    verts = np.vstack((ring+[-.3, 0, 0], ring+[.3, 0, 0], [0, 0, 1]))
    weights = np.zeros((13, 3)); weights[:6, 1] = 1; weights[6:12, 2] = 1; weights[12, 0] = 1
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [6, 7, 8], [6, 8, 9], [6, 9, 10], [6, 10, 11]])
    return RigData(verts.copy(), verts.copy(), faces, weights, np.array([[0., 0, 1], [-.3, 0, .5], [.3, 0, .5]]),
                   np.array([[0., 0, 1.2], [-.3, 0, 0], [.3, 0, 0]]), np.tile(np.eye(3), (3, 1, 1)),
                   np.array([-1, 0, 0]), np.eye(4), ['root', 'left', 'right'], [])


def test_clean_rigid_limbs_pass_and_probe_each_side():
    report, probe = q.evaluate_rig(clean_rig(), [0, -1, 0])
    assert report['status'] == 'passed'
    assert 'limb_0_lift' in report['poses'] and 'limb_1_lift' in report['poses']
    # Lifting one independently skinned leg cannot move the other leg.
    np.testing.assert_allclose(probe['verts'][1, 6:], probe['verts'][0, 6:], atol=1e-12)
    assert np.linalg.norm(probe['verts'][1, :6]-probe['verts'][0, :6]) > .1


def test_cross_limb_weight_on_one_vertex_is_not_hidden():
    rig = clean_rig(); rig.weights[0] = [0, .8, .2]
    report, _ = q.evaluate_rig(rig, [0, -1, 0])
    assert report['status'] == 'needs_review'
    assert report['limbs'][0]['cross_limb_weights']['failed_vertices'] == [0]
    assert report['limbs'][1]['cross_limb_weights']['passed']
    assert not report['limbs'][0]['pose_deformation']['passed']


def test_upper_limb_damage_cannot_hide_behind_clean_distal_region(monkeypatch):
    rig=clean_rig()
    original=q.limb_groups
    def regions(r):
        groups=original(r)
        # Emulate an upper-limb vertex excluded from the distal-only selection.
        groups[0]['distal']=np.array([1,2,3,4,5])
        return groups
    monkeypatch.setattr(q,'limb_groups',regions)
    rig.weights[0]=[0,.5,.5]
    report,_=q.evaluate_rig(rig,[0,-1,0])
    assert report['limbs'][0]['pose_deformation']['passed']
    assert not report['limbs'][0]['full_limb_deformation']['passed']
    assert 'left/full_limb_deformation' in report['failed_checks']


@pytest.mark.parametrize('defect', ['unweighted', 'nonfinite', 'cycle', 'facing'])
def test_invalid_inputs_cannot_pass(defect):
    rig = clean_rig(); front = [0, -1, 0]
    if defect == 'unweighted': rig.weights[0] = 0
    if defect == 'nonfinite': rig.weights[0, 1] = np.nan
    if defect == 'cycle': rig.parents[1] = 2
    if defect == 'facing': front = [0, 0, 1]
    report, probe = q.evaluate_rig(rig, front)
    assert report['status'] == 'needs_review' and probe is None


def test_scale_invariant_diagnostic():
    rig = clean_rig(); rig.weights[0] = [0, .8, .2]
    a, _ = q.evaluate_rig(rig, [0, -1, 0])
    for attr in ['verts_world', 'verts_arm', 'heads', 'tails']:
        setattr(rig, attr, getattr(rig, attr)*100)
    b, _ = q.evaluate_rig(rig, [0, -1, 0])
    assert a['failed_checks'] == b['failed_checks']
    assert a['limbs'][0]['pose_deformation']['peak_pct'] == pytest.approx(b['limbs'][0]['pose_deformation']['peak_pct'])


def test_cache_invalidated_by_rig_change_or_missing_pose_sheet(monkeypatch, tmp_path):
    rig = clean_rig(); calls = []
    monkeypatch.setattr(q, 'load_rig', lambda _: rig)
    monkeypatch.setattr(q, 'run_script', lambda *a, **kw: Path(kw['out']).write_bytes(b'inspected'))
    def render(rig, probe, path):
        calls.append(path); path.write_bytes(b'pose sheet')
    monkeypatch.setattr(q, 'pose_sheet', render)
    data, glb = tmp_path/'data.npz', tmp_path/'rig.glb'
    data.write_bytes(b'data'); glb.write_bytes(b'first')
    def run(): return q.qualify(None, data, glb, tmp_path/'quality', front=[0, -1, 0])
    run(); run(); assert len(calls) == 1
    glb.write_bytes(b'changed'); run(); assert len(calls) == 2
    calls[-1].unlink(); run(); assert len(calls) == 3


def test_rig_gate_blocks_before_backend_or_video(monkeypatch, tmp_path):
    from animagic import pipeline
    monkeypatch.setattr(pipeline, 'character_assets', lambda *a: {})
    monkeypatch.setattr(pipeline, 'check_character_rig', lambda *a: {'status': 'needs_review', 'report': 'rig/report.json'})
    def forbidden(*args): pytest.fail('Must not access a cloud provider for a failed rig')
    monkeypatch.setattr(pipeline, 'get_backend', forbidden)
    monkeypatch.setattr(pipeline, 'get_provider', forbidden)
    with pytest.raises(RuntimeError, match='Rig qualification needs review'):
        pipeline.run_concept(Settings(runs_dir=tmp_path), 'bad', 'jump')


def test_cli_check_rig_returns_review_exit(monkeypatch):
    from typer.testing import CliRunner
    from animagic.cli import app
    from animagic import pipeline
    monkeypatch.setattr(pipeline, 'check_character_rig', lambda *a, **k: {'status': 'needs_review'})
    assert CliRunner().invoke(app, ['check-rig', 'goat']).exit_code == 2


def test_diagnostic_override_cannot_promote_an_unqualified_rig():
    from animagic.pipeline import _apply_rig_status
    summary = {'status': 'passed', 'export': {'glb': 'motion.glb'}, 'candidate_export': {'glb': 'motion.glb'}}
    _apply_rig_status(summary, {'status': 'needs_review', 'report': 'rig/report.json'})
    assert summary['status'] == 'needs_review' and not summary['export']
    assert summary['candidate_export']['glb'] == 'motion.glb'


def test_changed_glb_cannot_pass_against_stale_solver_weights(monkeypatch, tmp_path):
    expected, actual = clean_rig(), clean_rig()
    actual.weights[:6] = [0, .5, .5]
    data, glb = tmp_path/'data.npz', tmp_path/'rig.glb'
    data.write_bytes(b'data'); glb.write_bytes(b'glb')
    monkeypatch.setattr(q, 'load_rig', lambda path: expected if path == data else actual)
    monkeypatch.setattr(q, 'run_script', lambda *a, **kw: Path(kw['out']).write_bytes(b'inspected'))
    monkeypatch.setattr(q, 'pose_sheet', lambda rig, probe, path: path.write_bytes(b'sheet'))
    report = q.qualify(None, data, glb, tmp_path/'quality', front=[0, -1, 0])
    assert report['status'] == 'needs_review'
    assert not report['checks']['prepared_rig_matches_export']['passed']
