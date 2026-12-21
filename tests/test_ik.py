import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from animagic.camera import PinholeCamera
from animagic.rig import RigData
from animagic.stages.fit import lbs
from animagic.stages.ik import solve_ik


def two_bone_rig(n=600, seed=0):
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


def side_camera(dist=8.0, f=1500.0, W=1280, H=720):
    # camera on +X looking toward -X, +Z up: camera axes x_c = -Y_w, y_c = +Z_w, z_c = +X_w
    R_wc = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
    t_wc = -R_wc @ np.array([dist, 0, 1.0])
    return PinholeCamera(R_wc=R_wc, t_wc=t_wc, f_px=f, cx=W / 2, cy=H / 2, width=W, height=H)


def test_ik_recovers_in_plane_bend():
    rig = two_bone_rig()
    cam = side_camera()
    T = 12
    angles = np.linspace(0, 40, T)  # child bends about the camera's viewing-plane normal (world X)
    R_gt = np.zeros((T, 2, 3, 3))
    tracks = np.zeros((T, rig.verts_arm.shape[0], 2))
    for t, a in enumerate(angles):
        R_root = np.eye(3)
        R_child = Rotation.from_euler("x", a, degrees=True).as_matrix()
        tt = np.zeros((2, 3))
        v = lbs(rig.verts_arm, rig.weights, rig.heads, np.stack([R_root, R_child]), tt)
        tracks[t] = cam.project(v)
        R_gt[t] = np.stack([R_root, R_child])
    idx = np.arange(rig.verts_arm.shape[0])
    res = solve_ik(rig, cam, idx, tracks, np.ones(tracks.shape[:2]), 24.0, __import__("pathlib").Path("/tmp/ik_test.bvh"),
                   iters=200, w_smooth=0.5, w_prior=0.001, w_twist=1.0)
    assert res.reproj_px_median < 1.5, res.reproj_px_median
    err = [Rotation.from_matrix(R_gt[t, 1].T @ res.R_world[t, 1]).magnitude() * 180 / np.pi for t in range(T)]
    assert max(err) < 4.0, err


def test_rejected_matches_cannot_pull_pose_through_visibility_floor(tmp_path):
    from animagic.stages.ik import solve_ik_views

    rig, cam = two_bone_rig(n=100), side_camera()
    tracks = np.repeat(cam.project(rig.verts_world)[None], 6, axis=0)
    accepted = np.ones(tracks.shape[:2], dtype=bool)
    accepted[2:5, :30] = False
    visibility = accepted.astype(float)
    corrupted = tracks.copy()
    corrupted[~accepted] += [250.0, -150.0]

    def solve(points, label, masked):
        view = dict(cams=cam, vert_idx=np.arange(100), tracks=points, visibility=visibility)
        if masked:
            view["observation_mask"] = accepted
        return solve_ik_views(rig, [view], 6, 24.0, tmp_path / f"{label}.bvh", iters=40, vis_floor=0.3)

    clean = solve(tracks, "clean", True)
    rejected = solve(corrupted, "rejected", True)
    soft_only = solve(corrupted, "soft_only", False)
    np.testing.assert_allclose(rejected.R_world, clean.R_world, atol=1e-12)
    np.testing.assert_allclose(rejected.t_root, clean.t_root, atol=1e-12)
    assert np.max(np.abs(soft_only.t_root - clean.t_root)) > 1e-3


@pytest.mark.parametrize("solver", ["views", "multi"])
def test_unclassified_hinge_axes_leave_motion_unconstrained(tmp_path, solver):
    import torch
    from animagic.stages.ik import IKModel, solve_ik_multi, solve_ik_views

    rig, cam = two_bone_rig(n=100), side_camera()
    idx = np.arange(100)
    aa = torch.zeros((6, 2, 3), dtype=torch.float64)
    aa[:, 1, 0] = torch.linspace(0, 0.7, 6)
    tracks = IKModel(rig, cam, idx)(aa, torch.zeros((6, 3), dtype=torch.float64))[0].numpy()
    view = dict(cams=cam, cam=cam, vert_idx=idx, tracks=tracks, visibility=np.ones(tracks.shape[:2]))
    def solve(label, **kwargs):
        if solver == "multi":
            return solve_ik_multi(rig, [view], 24, tmp_path/f'{label}.bvh', iters=60, **kwargs)
        return solve_ik_views(rig, [view], 6, 24, tmp_path/f'{label}.bvh', iters=60, **kwargs)
    plain = solve("plain")
    unclassified = solve("unclassified", hinge_axes=np.zeros((2, 3)), w_hinge=2.0)
    np.testing.assert_allclose(unclassified.R_world, plain.R_world, atol=1e-12)
    np.testing.assert_allclose(unclassified.t_root, plain.t_root, atol=1e-12)
