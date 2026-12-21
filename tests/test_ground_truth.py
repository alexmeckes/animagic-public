from copy import deepcopy

import numpy as np
import pytest

from animagic.ground_truth import align_vertices
from test_ik import two_bone_rig


def test_correspondence_handles_reordered_and_split_vertices():
    source = two_bone_rig(n=12)
    rig = deepcopy(source)
    order = np.array([8, 3, 3, 0, 11, 6, 1, 10, 5, 7, 2, 4, 9])
    rig.verts_world = source.verts_world[order]
    rig.weights = source.weights[order]
    motion = np.stack([source.verts_world, source.verts_world + [0.1, 0.2, 0.3]])
    aligned, report = align_vertices(rig, source, motion)
    np.testing.assert_array_equal(aligned, motion[:, order])
    assert report['method'] == 'rest_position_and_skin_weights'


def test_correspondence_rejects_changed_skinning():
    source = two_bone_rig(n=12)
    rig = deepcopy(source)
    rig.weights[0] = [0.5, 0.5]
    with pytest.raises(ValueError, match='no matching source'):
        align_vertices(rig, source, source.verts_world[None])


def test_coincident_vertices_with_different_motion_are_not_silently_merged():
    source = two_bone_rig(n=12)
    source.verts_world[1] = source.verts_world[0]
    source.weights[1] = source.weights[0]
    rig = deepcopy(source)
    rig.verts_world = rig.verts_world[:1]
    rig.weights = rig.weights[:1]
    motion = np.repeat(source.verts_world[None], 2, axis=0)
    motion[1, 1, 0] += 0.1
    with pytest.raises(ValueError, match='trajectories differ'):
        align_vertices(rig, source, motion)
