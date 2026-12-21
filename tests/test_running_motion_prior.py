from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from experiments.running_motion_prior import infer_schedule


def seed():
    names = ['Hip', 'L_Thigh', 'L_Calf', 'L_Foot', 'R_Thigh', 'R_Calf', 'R_Foot']
    heads = np.array([[0, 0, 1], [.1, 0, 1], [.1, 0, .5], [.1, 0, 0],
                      [-.1, 0, 1], [-.1, 0, .5], [-.1, 0, 0]])
    frames = np.arange(200)
    R = np.tile(np.eye(3), (len(frames), len(names), 1, 1))
    P = np.tile(heads, (len(frames), 1, 1))
    P[:, 3, 1] = -.3*np.cos(2*np.pi*(frames-8)/32)
    P[:, 6, 1] = -P[:, 3, 1]
    return SimpleNamespace(bone_names=names, heads=heads), R, P, frames


def test_schedule_finds_cadence_and_leaves_alternating_flight():
    rig, R, P, frames = seed()
    phase, stance, clearance, report = infer_schedule(rig, R, P, frames, 24)
    assert report['period_frames'] == pytest.approx(32)
    assert not stance.all(1).any()
    assert (~stance.any(1)).sum() > 40
    assert np.all(clearance[stance] == 0)
    assert np.all(clearance[~stance] > 0)
    assert report['belt_speed'] > 0


def test_schedule_is_invariant_to_world_heading_and_translation():
    rig, R, P, frames = seed()
    base = infer_schedule(rig, R, P, frames, 24)
    rotation = Rotation.from_euler('z', 73, degrees=True).as_matrix()
    shifted = infer_schedule(rig, rotation@R, P@rotation.T+[3, -7, 0], frames, 24)
    np.testing.assert_allclose(base[0], shifted[0], atol=1e-10)
    np.testing.assert_array_equal(base[1], shifted[1])
    assert base[3]['belt_speed'] == pytest.approx(shifted[3]['belt_speed'])


def test_ambiguous_or_nonrunning_seed_does_not_silently_get_a_schedule():
    rig, R, P, frames = seed()
    with pytest.raises(ValueError, match='leave flight'):
        infer_schedule(rig, R, P, frames, 24, duty=.5)
    with pytest.raises(ValueError, match='Insufficient repeated'):
        infer_schedule(rig, R, np.tile(rig.heads, (len(frames), 1, 1)), frames, 24)
