"""Second-pass helpers: part-relative point weights, jump rejection, and the stabilized tracking crop."""
import numpy as np

from animagic.stages.ik import reject_part_jumps, track_point_weights
from animagic.stages.track import crop_windows


def test_part_relative_weights_keep_a_badly_fitted_limb():
    T = 10
    res = np.array([[2, 2, 20, 9, 9, 9]] * T, float)  # px; character 300 px tall
    vis = np.ones((T, 6))
    parts = np.array([0, 0, 0, 1, 1, 1])
    g = track_point_weights(res, vis, 300.0)
    p = track_point_weights(res, vis, 300.0, part_ids=parts)
    assert g[2] == 0 and p[2] == 0            # a true outlier in the body is dropped either way
    assert g[3] < 0.5 and p[3] == 1.0         # a whole limb at 3% is kept relative to its own part


def test_reject_part_jumps_marks_only_the_jumped_track():
    T = 10
    pred = np.zeros((T, 10, 2))
    pred[:, :, 0] = np.r_[np.arange(5), 50 + np.arange(5)]   # part A around x=0..4, part B around x=50..54
    part = np.r_[np.zeros(5, int), np.ones(5, int)]
    tracks = np.zeros((T, 2, 2))
    tracks[:, 0, 0] = 52.0   # vertex 2 (part A) tracked onto part B
    tracks[:, 1, 0] = 2.5    # vertex 3 fine
    vis, n = reject_part_jumps(tracks, np.ones((T, 2)), pred, np.array([2, 3]), part, char_height_px=300.0)
    assert n == T and vis[:, 0].sum() == 0 and vis[:, 1].sum() == T


def test_crop_windows_follow_the_character():
    rng = np.random.default_rng(0)
    T = 48
    tr = np.zeros((T, 20, 2))
    tr[:, :, 0] = np.linspace(300, 700, T)[:, None] + rng.random(20) * 400  # a long, low character
    tr[:, :, 1] = 300 + rng.random(20) * 150
    cw = crop_windows(tr, np.ones((T, 20)), 1280, 720, aspect=4 / 3)
    w, h = cw["size"]
    assert abs(w / h - 4 / 3) < 0.05
    free = crop_windows(tr, np.ones((T, 20)), 1280, 720)
    assert free["size"][1] < h and free["magnification_xy"][1] > cw["magnification_xy"][1] and free["magnification"] > 2
    assert cw["origins"][-1, 0] > cw["origins"][0, 0] + 300          # the window moved with the character
    assert (cw["origins"][:, 0] >= 0).all() and (cw["origins"][:, 0] + w <= 1280).all()


def test_mirror_pairs_by_name_and_geometry():
    from animagic.rig import mirror_name, mirror_pairs
    assert mirror_name("b_LeftFoot02_018") == "b_RightFoot02_018"
    assert mirror_name("thigh.L") == "thigh.R" and mirror_name("spine") is None
    names = ["root", "hip", "thigh.L", "thigh.R", "arm_l", "arm_r", "legA", "legB"]
    heads = np.array([[0, 0, 1], [0, 0, 0.8], [0.2, 0, 0.5], [-0.2, 0, 0.5], [0.3, 1, 0.5], [-0.3, 1, 0.5], [0.25, 0.5, 0.3], [-0.25, 0.5, 0.3]], float)
    p = mirror_pairs(names, heads)
    assert p[2] == 3 and p[4] == 5 and p[6] == 7 and 0 not in p and 1 not in p


def test_safe_points_drops_other_limb_slivers():
    from animagic.stages.ik import safe_points
    # part 0: a blob of 20 points; part 1 (a non-adjacent bone): a 2-point sliver 2 px from it, plus its own far blob
    rng = np.random.default_rng(0)
    pix = np.concatenate([rng.random((20, 2)) * 20, [[21.5, 10.0], [22.0, 11.0]], 200 + rng.random((20, 2)) * 20])
    pix[0] = [19.5, 10.0]                                              # a blob point right next to the sliver
    part = np.array([0] * 20 + [1] * 2 + [1] * 20)
    parents = np.array([-1, -1])
    keep = safe_points(pix, np.ones(len(pix), bool), part, parents, margin_px=4.0)
    assert 20 not in keep and 21 not in keep          # the sliver goes
    assert (keep >= 22).sum() == 20                   # the far blob stays whole


def test_duplicate_tracks_drop_the_far_copy():
    from animagic.stages.ik import reject_duplicate_tracks
    T = 20
    traj = np.cumsum(np.random.default_rng(1).random((T, 2)), axis=0) * 5
    tracks = np.stack([traj, traj + 0.5, traj + 300], axis=1)      # points 0 and 1 share a trajectory, 2 is elsewhere
    vis = np.ones((T, 3))
    vert_idx = np.array([0, 1, 2])
    part = np.array([0, 1, 1])                                      # 0 and 1 belong to different, non-adjacent bones
    parents = np.array([-1, -1])
    depth0 = np.array([1.0, 5.0, 5.0])                              # point 1 is the far one
    out, n = reject_duplicate_tracks(tracks, vis, vert_idx, part, parents, depth0, char_height_px=300.0)
    assert n == T and out[:, 1].sum() == 0 and out[:, 0].sum() == T and out[:, 2].sum() == T


def test_belt_velocity_from_planted_feet():
    from animagic.stages.cleanup import belt_velocity, stance_frames
    T = 40
    z = np.maximum(0.0, np.sin(np.linspace(0, 4 * np.pi, T))) * 10   # foot planted half the time, lifts twice
    st = stance_frames(z, char_height=100.0, band=0.02)
    assert st.sum() > 4 and not st[np.argmax(z)]
    c = np.zeros((T, 3))
    c[:, 0] = -np.arange(T) * 2.0                                 # foot moves backward 2 units/frame (treadmill)
    v = belt_velocity([{"centroid": c}], [st], diag=100.0)
    assert abs(v[st][:, 0].mean() - 2.0) < 0.5 and abs(v[:, 1]).max() < 1e-9
