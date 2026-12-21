import numpy as np
from scipy.spatial.transform import Rotation

from animagic.rig import RigData
from animagic.stages.fit import bone_transform, fit_frame, lbs


def two_bone_rig(n=400, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.uniform(0, 2, n)
    xy = rng.normal(0, 0.15, (n, 2))
    verts = np.column_stack([xy, z])
    heads = np.array([[0, 0, 0.0], [0, 0, 1.0]])
    tails = np.array([[0, 0, 1.0], [0, 0, 2.0]])
    w1 = np.clip((z - 0.8) / 0.4, 0, 1)
    W = np.column_stack([1 - w1, w1])
    return RigData(verts_world=verts, verts_arm=verts, faces=np.zeros((0, 3), np.int32), weights=W, heads=heads,
                   tails=tails, rest_rot=np.tile(np.eye(3), (2, 1, 1)), parents=np.array([-1, 0]),
                   arm_world=np.eye(4), bone_names=["root", "child"], objects=[])


def test_fit_recovers_lbs_pose():
    rig = two_bone_rig()
    R_root = Rotation.from_euler("xyz", [10, 0, 20], degrees=True).as_matrix()
    R_child = R_root @ Rotation.from_euler("xyz", [45, 0, 0], degrees=True).as_matrix()
    t_root = np.array([0.1, -0.05, 0.02])
    pivot_child = R_root @ (rig.heads[1] - rig.heads[0]) + rig.heads[0] + t_root
    t_child = pivot_child - rig.heads[1]
    R = np.stack([R_root, R_child])
    t = np.stack([t_root, t_child])
    target = lbs(rig.verts_arm, rig.weights, rig.heads, R, t)
    R_fit, t_fit, fitted = fit_frame(rig, target, iters=4)
    err = np.linalg.norm(fitted - target, axis=1).mean() / rig.diag
    assert err < 2e-3, err
    np.testing.assert_allclose(R_fit[0], R_root, atol=2e-2)
    np.testing.assert_allclose(R_fit[1], R_child, atol=5e-2)


def test_bone_transform_pivot():
    rest = np.array([[0, 0, 1.0]])
    head = np.array([0, 0, 1.0])
    R = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    np.testing.assert_allclose(bone_transform(rest, head, R, np.zeros(3)), rest, atol=1e-12)
