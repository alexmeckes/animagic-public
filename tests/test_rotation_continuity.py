import numpy as np
from scipy.spatial.transform import Rotation
from animagic.rotation_continuity import stabilize_axial_roll


def test_rigid_turn_and_constant_roll_velocity_are_preserved():
    t=np.linspace(0,1,81)
    body=Rotation.from_euler('z',(t*2*np.pi)[:,None]).as_matrix()
    local=Rotation.from_euler('x',(t*4*np.pi)[:,None]).as_matrix()
    actual,_=stabilize_axial_roll(body@local,body,[1,0,0])
    np.testing.assert_allclose(actual,body@local,atol=1e-10)


def test_twist_spike_reduced_without_moving_segment_or_exceeding_bound():
    t=np.linspace(0,1,81);body=Rotation.from_euler('z',(t*2*np.pi)[:,None]).as_matrix()
    swing=Rotation.from_euler('y',(.5*np.sin(t*2*np.pi))[:,None]).as_matrix()
    twist=np.zeros(81);twist[40]=np.deg2rad(65)
    before=body@swing@Rotation.from_euler('x',twist[:,None]).as_matrix()
    after,report=stabilize_axial_roll(before,body,[1,0,0])
    np.testing.assert_allclose(after@np.array([1,0,0]),before@np.array([1,0,0]),atol=1e-10)
    assert np.max(abs(report['correction_degrees']))<=30+1e-8
    assert np.linalg.norm(np.diff(report['smoothed_twist_radians'],n=2))<np.linalg.norm(np.diff(report['raw_twist_radians'],n=2))*.65
    np.testing.assert_array_equal(after[[0,-1]],before[[0,-1]])


def test_whole_sequence_rotation_covariance():
    t=np.linspace(0,1,45);body=Rotation.from_euler('z',(t*2)[:,None]).as_matrix()
    r=body@Rotation.from_euler('y',np.sin(t*7)[:,None]).as_matrix()
    q=Rotation.from_euler('xyz',[.4,-.3,.9]).as_matrix()
    a,_=stabilize_axial_roll(r,body,[1,0,0]);b,_=stabilize_axial_roll(q@r,q@body,[1,0,0])
    np.testing.assert_allclose(b,q@a,atol=1e-10)
