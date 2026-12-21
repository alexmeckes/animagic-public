import numpy as np
import pytest
import torch
from animagic.reference_motion import CyclicExemplar,reference_weights,align
from animagic.stages.ik import solve_ik_views
from test_ik import two_bone_rig,side_camera


def test_cycle_interpolates_rotation_wrap_without_zero_pose(tmp_path):
    rig=two_bone_rig(n=20);local=np.zeros((5,2,3));local[:,1,0]=np.deg2rad([170,175,-180,-175,170]);path=tmp_path/'prior.npz'
    np.savez(path,local=local,root=np.zeros((5,3)),period_frames=4,bone_names=np.array(rig.bone_names))
    prior=CyclicExemplar(path,rig);pose,_=prior.sample(4,4,.375)
    assert np.all(abs(pose[:,1,0])>np.deg2rad(165))
    repeated,_=prior.sample(8,4,0);np.testing.assert_allclose(repeated[:4],repeated[4:],atol=1e-12)


def test_unknown_bones_rejected(tmp_path):
    rig=two_bone_rig(n=20);path=tmp_path/'prior.npz';np.savez(path,local=np.zeros((5,2,3)),root=np.zeros((5,3)),period_frames=4,bone_names=['different','child'])
    with pytest.raises(ValueError,match='correspondence'):CyclicExemplar(path,rig)


def test_descendant_observations_constrain_unweighted_parent():
    rig=two_bone_rig(n=100);cam=side_camera();mask=np.ones((6,100),bool)
    view=dict(cams=cam,tracks=np.repeat(cam.project(rig.verts_world)[None],6,axis=0),vert_idx=np.arange(100),visibility=np.ones((6,100)),observation_mask=mask)
    w,counts=reference_weights(rig,[view],6);assert np.all(w==.04)
    hidden=(rig.weights[:,1]>.001);view['observation_mask'][:,hidden]=False
    w,counts=reference_weights(rig,[view],6);assert np.all(w[:,1]==2) and np.all(w[:,0]<2)


def test_action_reference_drives_missing_joint_but_no_prior_is_unchanged(tmp_path):
    rig=two_bone_rig(n=50);cam=side_camera();idx=np.arange(50);tracks=np.repeat(cam.project(rig.verts_world)[None],6,axis=0)
    accepted=np.broadcast_to(rig.weights[:,1]<.001,(6,50)).copy()
    view=dict(cams=cam,tracks=tracks,vert_idx=idx,visibility=np.ones((6,50)),observation_mask=accepted)
    local=np.zeros((6,2,3));local[:,1,0]=.6
    ref={'local':local,'weights':np.ones((6,2))*2}
    base=solve_ik_views(rig,[view],6,24,tmp_path/'base.bvh',iters=60,w_floor=0)
    prior=solve_ik_views(rig,[view],6,24,tmp_path/'prior.bvh',iters=60,w_floor=0,pose_reference=ref)
    from scipy.spatial.transform import Rotation
    b=Rotation.from_matrix(base.R_world[:,1]).as_rotvec()[:,0].mean();a=Rotation.from_matrix(prior.R_world[:,1]).as_rotvec()[:,0].mean()
    assert abs(a-.6)<abs(b-.6)*.2
    with pytest.raises(ValueError,match='pose reference'):
        solve_ik_views(rig,[view],6,24,tmp_path/'bad.bvh',iters=1,pose_reference={'local':local,'weights':-ref['weights']})


def test_retarget_alignment_handles_opposite_directions():
    a=np.array([1.,0,0]);R=align(a,-a);np.testing.assert_allclose(R@a,-a,atol=1e-12);assert np.linalg.det(R)==pytest.approx(1)


def test_exemplar_registration_removes_constant_origin_offset(tmp_path):
    rig=two_bone_rig(n=20);roots=np.column_stack([np.zeros(5),np.zeros(5),[0,.1,0,-.1,0]])
    samples=[]
    for name,offset in [('base',np.zeros(3)),('shifted',np.array([3.,-2.,.562]))]:
        path=tmp_path/f'{name}.npz';np.savez(path,local=np.zeros((5,2,3)),root=roots+offset,period_frames=4,bone_names=rig.bone_names)
        samples.append(CyclicExemplar(path,rig).sample(8,4,0)[1])
    np.testing.assert_allclose(*samples,atol=1e-12)
    assert np.ptp(samples[0][:,2])==pytest.approx(.2)
