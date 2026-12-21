from types import SimpleNamespace

import numpy as np

from animagic.camera import PinholeCamera
from animagic.rig import RigData
from animagic.stages.contact_cleanup import cleanup_contacts, contact_plan, fk, paw_groups, terminal_rest
from animagic.stages.contact_cleanup import support_weights
from animagic.stages.cleanup import motion_vertices


def legs_rig(scale=1.):
    # Two limb branches, each with a knee and toe. Low points on ankle and
    # toe belong to the same paw; the shared body must stay outside leg IK.
    heads = np.array([[0, 0, .8], [-.2, 0, .8], [-.2, 0, .4], [-.2, 0, .05],
                      [.2, 0, .8], [.2, 0, .4], [.2, 0, .05]])*scale
    parents = np.array([-1, 0, 1, 2, 0, 4, 5])
    v, weights = [], []
    for bone in [2, 3, 5, 6]:
        for j in range(8):
            v.append([heads[bone, 0], (-.07 + .02*j)*scale, (.005 if bone in [2, 5] else 0)*scale])
            weights.append(np.eye(7)[bone])
    v.append([0, 0, scale]); weights.append(np.eye(7)[0])
    v = np.array(v)
    return RigData(v, v.copy(), np.empty((0, 3), int), np.array(weights), heads,
                   heads+[0, 0, .1*scale], np.tile(np.eye(3), (7, 1, 1)), parents,
                   np.eye(4), [str(i) for i in range(7)], [])


def test_paws_merge_sole_bones_without_including_body():
    groups = paw_groups(legs_rig())
    assert [g['bones'] for g in groups] == [[1, 2, 3], [4, 5, 6]]
    assert [len(g['vert_idx']) for g in groups] == [16, 16]


def test_flight_does_not_interpolate_future_landing_velocity():
    T, fps = 36, 24
    centers = np.zeros((T, 2, 3)); centers[:, :, 1] = np.arange(T)[:, None]*.003
    low = np.zeros((T, 2)); low[12:22] = .1
    s, air, off = contact_plan(centers, low, 0, 1, fps, [0, -1, 0])
    changed = centers.copy(); changed[22:, :, 1] += np.arange(T-22)[:, None]*.03
    _, _, other = contact_plan(changed, low, 0, 1, fps, [0, -1, 0])
    assert not s[air].any()
    np.testing.assert_allclose(off[13:22], other[13:22])


def test_stop_does_not_depend_on_clip_end_or_missing_observations():
    T, fps = 72, 24
    centers = np.zeros((T, 2, 3)); centers[:, :, 0] = np.arange(T)[:, None]*.01
    low = np.zeros((T, 2))
    tr = np.tile(np.column_stack([np.arange(20), np.arange(20)])[None], (T, 1, 1)).astype(float)
    views = [dict(tracks=tr, visibility=np.ones((T, 20)))]
    assert terminal_rest(centers, low, 0, 1, fps, views, T) is None
    centers[35:] = centers[35]
    stop = terminal_rest(centers, low, 0, 1, fps, views, T)
    assert stop is not None and 30 <= stop <= 40
    views[0]['visibility'][:] = 0
    assert terminal_rest(centers, low, 0, 1, fps, views, T) is None


def test_ground_correction_preserves_horizontal_root_and_airborne_poses(tmp_path):
    import torch
    torch.set_num_threads(2)
    rig = legs_rig()
    T = 12
    local = np.zeros((T, 7, 3)); root = np.tile([0, 0, -.025], (T, 1))
    root[4:8, 2] = .2
    R, t = fk(rig, local, root)
    cam = PinholeCamera(np.eye(3), np.array([0, 0, -4.]), 500, 256, 256, 512, 512)
    verts = motion_vertices(rig, R, t)
    view = dict(cams=cam, tracks=np.stack([cam.project(v) for v in verts]),
                visibility=np.ones((T, len(verts[0]))), vert_idx=np.arange(len(verts[0])))
    result = cleanup_contacts(rig, SimpleNamespace(R_world=R, t_root=t), views=[view], T=T, fps=24,
                              out_bvh=tmp_path/'fixed.bvh', infer_travel=False)
    v = motion_vertices(rig, result['R_world'], result['t_all'])
    np.testing.assert_allclose(result['t_all'][:, 0, :2], t[:, 0, :2], atol=1e-12)
    assert np.all(result['t_all'][:, 0, 2] >= t[:, 0, 2]-1e-12)
    np.testing.assert_allclose(v[4:8], verts[4:8], atol=1e-12)
    assert v[:, :-1, 2].min() > -.002
    from animagic.stages.ik import params_from_result
    corrected, _ = params_from_result(rig, result['R_world'], result['t_all'])
    # A planar contact correction must not twist the paw to obtain clearance.
    np.testing.assert_allclose(corrected[:, 1:, 1:], 0, atol=1e-10)
    assert np.rad2deg(np.abs(corrected[:, [3, 6], 0])).max() <= 15.0001


def test_contact_plan_is_scale_invariant_and_stop_has_no_belt_drift():
    rng = np.random.default_rng(4)
    centers = rng.normal(0, .0001, (48, 4, 3)); low = np.zeros((48, 4))
    a = contact_plan(centers, low, 0, 1, 24, [0, -1, 0], stop=20)
    b = contact_plan(centers*100, low*100, 0, 100, 24, [0, -1, 0], stop=20)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[2]*100, b[2], atol=1e-12)
    np.testing.assert_allclose(np.diff(a[2][20:], axis=0), 0, atol=1e-12)


def test_rotated_nonsole_paw_geometry_cannot_hide_below_floor(tmp_path):
    rig = legs_rig()
    rig.verts_world = np.r_[rig.verts_world, [[-.2, -.25, .09]]]
    rig.verts_arm = rig.verts_world.copy()
    rig.weights = np.r_[rig.weights, np.eye(7)[3:4]]
    assert len(rig.verts_world)-1 not in paw_groups(rig)[0]['vert_idx']
    local = np.zeros((8, 7, 3)); local[:, 3, 0] = .5
    R, t = fk(rig, local, np.zeros((8, 3)))
    verts = motion_vertices(rig, R, t)
    assert verts[:, -1, 2].min() < -.03
    cam = PinholeCamera(np.eye(3), np.array([0, 0, -4.]), 500, 256, 256, 512, 512)
    view = dict(cams=cam, tracks=np.stack([cam.project(v) for v in verts]),
                visibility=np.ones(verts.shape[:2]), vert_idx=np.arange(verts.shape[1]))
    result = cleanup_contacts(rig, SimpleNamespace(R_world=R, t_root=t), views=[view], T=8, fps=24,
                              out_bvh=tmp_path/'rotated.bvh', infer_travel=False)
    final = motion_vertices(rig, result['R_world'], result['t_all'])
    assert final[:, :, 2].min() > -.002


def test_sole_support_releases_toe_off_and_skips_brief_contacts():
    planted = np.zeros(40, bool)
    planted[2:6] = True  # Brief toe contact: do not demand a flat sole.
    planted[10:24] = True
    planted[27:] = True  # A held ending should not release just because the clip ends.
    w = support_weights(planted, 24)
    assert not w[:10].any() and not w[~planted].any()
    assert w[10] == w[23] == 0 and w[15] == 1
    assert w[11] < w[12] < w[13]
    assert w[21] > w[22] > w[23]
    assert w[-1] == 1
