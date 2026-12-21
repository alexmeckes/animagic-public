import numpy as np

from animagic import bvh as bvhlib


def make_chain():
    j0 = bvhlib.Joint("root", np.array([0.0, 0.0, 1.0]), ["Xposition", "Yposition", "Zposition", "Zrotation", "Yrotation", "Xrotation"], None)
    j1 = bvhlib.Joint("child", np.array([0.0, 0.0, 0.5]), ["Zrotation", "Yrotation", "Xrotation"], 0)
    j2 = bvhlib.Joint("child_end", np.array([0.0, 0.0, 0.25]), [], 1, end_site=True)
    j0.children = [1]
    j1.children = [2]
    joints = [j0, j1, j2]
    n = bvhlib.assign_channel_starts(joints)
    motion = np.zeros((3, n))
    motion[:, 0:3] = [0, 0, 1.0]
    motion[1, 3] = 90.0  # root Z rotation
    motion[2, 6] = 90.0  # child Z rotation
    return bvhlib.Bvh(joints, 1 / 24, motion)


def test_roundtrip(tmp_path):
    b = make_chain()
    path = tmp_path / "a.bvh"
    bvhlib.write(b, path)
    c = bvhlib.load(path)
    assert [j.name for j in c.joints] == [j.name for j in b.joints]
    assert c.n_frames == 3 and abs(c.fps - 24) < 1e-3
    np.testing.assert_allclose(c.motion, b.motion, atol=1e-5)


def test_fk_world_rotation_is_delta():
    b = make_chain()
    pos, rot = bvhlib.forward_kinematics(b)
    np.testing.assert_allclose(pos[0, 1], [0, 0, 1.5], atol=1e-9)
    # root rotated 90 deg about Z: child offset (0,0,0.5) is along Z so position unchanged, rotation is Rz(90)
    np.testing.assert_allclose(rot[1, 1], bvhlib.rot_axis(2, 90), atol=1e-9)
    # child rotated alone: root identity, child world = Rz(90)
    np.testing.assert_allclose(rot[2, 1], bvhlib.rot_axis(2, 90), atol=1e-9)
    np.testing.assert_allclose(rot[2, 0], np.eye(3), atol=1e-9)
