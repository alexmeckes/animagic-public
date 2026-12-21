"""Checks the reusable fitting contract without boar-specific data."""

import json

import numpy as np
import pytest

from animagic.animal_skin_fit import _frames, fit, load_profile, rest_correspondence
from animagic.rig import RigData


def tiny_rig():
    vertices = np.array([
        [0, 0, 0], [.1, 0, 0], [0, .1, 0], [.1, .1, .1],
        [0, 0, 1], [.2, 0, 1], [0, .2, 1], [.2, .2, 1.1],
    ], dtype=float)
    weights = np.zeros((len(vertices), 2))
    weights[:4, 0] = 1
    weights[4:, 1] = 1
    return RigData(
        verts_world=vertices, verts_arm=vertices.copy(), faces=np.array([[0, 1, 2]]),
        weights=weights, heads=np.array([[0, 0, 0], [0, 0, 1]], dtype=float),
        tails=np.array([[0, 0, 1], [0, 0, 2]], dtype=float),
        rest_rot=np.repeat(np.eye(3)[None], 2, axis=0), parents=np.array([-1, 0]),
        arm_world=np.eye(4), bone_names=["torso", "front_leg_right"], objects=[],
    )


def tiny_profile():
    return {
        "version": 1, "name": "two_bone_synthetic", "frames": "all",
        "bone_limits_deg": {"torso": [0, 0, 0], "front_leg_right": [0, 0, 30]},
        "sample_seed": 12, "uniform_sample_vertices": 8,
        "extra_sample_region": None, "diagnostic_region": None,
        "max_rest_distance": 1e-5, "max_opening_target_distance": 1e-5,
        "duplicate_rest_radius": 1e-7,
        "max_duplicate_trajectory_gap": 1e-5,
        "optimizer": {"lr": .75, "max_iter": 120, "max_eval": 160,
                      "history_size": 20, "tolerance_grad": 1e-9,
                      "tolerance_change": 1e-11, "torch_threads": 2},
        "loss": {"angle_l2": 0, "root_z_l2": 0,
                 "angle_second_difference": 0, "root_second_difference": 0},
    }


def test_profile_requires_exact_bone_names(tmp_path):
    rig = tiny_rig()
    profile = tiny_profile()
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(profile))
    assert load_profile(path, rig)["name"] == "two_bone_synthetic"
    del profile["bone_limits_deg"]["front_leg_right"]
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="missing=.*front_leg_right"):
        load_profile(path, rig)
    profile["bone_limits_deg"]["front_leg_right"] = [0, 0, 30]
    profile["bone_limits_deg"]["unseen_bone"] = [20, 20, 20]
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="extra=.*unseen_bone"):
        load_profile(path, rig)


def test_correspondence_rejects_divergent_seam_copies():
    rig = tiny_rig()
    original = np.concatenate([rig.verts_world, rig.verts_world[:1]])
    dense = np.repeat(original[None], 2, axis=0)
    dense[1, :, 0] += .1
    index, audit = rest_correspondence(rig, original, dense, tiny_profile())
    assert len(index) == len(rig.verts_world)
    assert audit["coincident_source_pairs"] == 1
    dense[1, -1, 0] += .01
    with pytest.raises(ValueError, match="different trajectories"):
        rest_correspondence(rig, original, dense, tiny_profile())


def test_sparse_frames_are_rejected_to_preserve_export_timing():
    np.testing.assert_array_equal(_frames([0, 1, 2], 4), [0, 1, 2])
    with pytest.raises(ValueError, match="consecutive frames"):
        _frames([0, 2], 3)


def test_two_bone_known_pose_fits_without_boar_names_or_regions():
    rig = tiny_rig()
    target = np.repeat(rig.verts_world[None], 2, axis=0)
    angle = np.deg2rad(20)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    target[1, :4] += [0.1, 0, 0]
    target[1, 4:] = (rig.verts_arm[4:] - rig.heads[1]) @ rotation.T + rig.heads[1] + [0.1, 0, 0]
    arrays, report = fit(rig, target, _frames("all", 2), tiny_profile())
    np.testing.assert_allclose(arrays["evaluated"]["vertices"], target, atol=2e-4)
    assert report["surface_p95_over_height"] < 2e-4
    assert report["spatial_holdout_vertices"] == 0
    assert report["contact_status"] == "not_evaluated"
    assert arrays["motion"]["angles"][1, 1, 2] == pytest.approx(angle, abs=.01)
    np.testing.assert_allclose(arrays["motion"]["root"][0], 0)
    target[0, 0, 0] += .01
    with pytest.raises(ValueError, match="Opening dense target"):
        fit(rig, target, _frames("all", 2), tiny_profile())
