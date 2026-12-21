import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from animagic.pose_decode import Hinge,decode_joints


def test_rotated_bent_chain_recovers_geometry_and_roll():
    heads=np.array([[0.,0,0],[1.,0,0],[2.,0,0]])
    upper=Rotation.from_euler('xyz',[25,40,65],degrees=True).as_matrix()
    hinge=Rotation.from_euler('z',-80,degrees=True).as_matrix()
    root=np.array([2.,3,4]);target=np.array([root,root+upper[:,0],root+upper[:,0]+(upper@hinge)[:,0]])
    r=decode_joints(heads,[-1,0,1],target[None],[Hinge(0,1,2,(0,0,-1),(0,150))])
    np.testing.assert_allclose(r['position'][0],target,atol=1e-10)
    np.testing.assert_allclose(r['R'][0,0],upper,atol=1e-10)
    np.testing.assert_allclose(r['R'][0,1],upper@hinge,atol=1e-10)


def test_short_targets_do_not_shrink_rig_and_report_bound_conflict():
    heads=np.array([[0.,0,0],[1.,0,0],[2.,0,0]])
    r=decode_joints(heads,[-1,0,1],np.array([[[0.,0,0],[.4,0,0],[0.,0,0]]]),[Hinge(0,1,2,(0,0,-1),(0,100))])
    np.testing.assert_allclose(np.linalg.norm(np.diff(r['position'],axis=1),axis=-1),1.)
    assert np.isclose(np.rad2deg(r['hinge_angles'][0,1]),100)
    assert r['hinge_cosine_residual'][0,1]>.1


def test_near_straight_noise_carries_roll_and_flags_uncertainty():
    heads=np.array([[0.,0,0],[1.,0,0],[2.,0,0]])
    target=np.tile(heads,(20,1,1));target[:,2,1]=np.sin(np.arange(20))*1e-5
    target[:,2,2]=np.cos(np.arange(20))*1e-5
    r=decode_joints(heads,[-1,0,1],target,[Hinge(0,1,2,(0,0,-1),(0,150))])
    assert r['weak_bend_plane'][:,1].all()
    np.testing.assert_allclose(r['R'][:,0],np.tile(np.eye(3),(20,1,1)),atol=1e-8)
    assert r['unobserved_leaf_joints'].tolist()==[2]


def test_missing_direction_stays_finite_and_is_not_silent():
    heads=np.array([[0.,0,0],[1.,0,0],[2.,0,0]])
    r=decode_joints(heads,[-1,0,1],np.zeros((1,3,3)),[Hinge(0,1,2,(0,0,-1),(0,150))])
    assert r['missing_direction'][0,0] and np.isfinite(r['position']).all()


def test_invalid_hierarchy_and_axis_fail():
    h=np.array([[0.,0,0],[1.,0,0],[2.,0,0]])
    with pytest.raises(ValueError):decode_joints(h,[-1,2,0],h[None])
    with pytest.raises(ValueError):decode_joints(h,[-1,0,1],h[None],[Hinge(0,1,2,(0,0,2),(0,150))])
