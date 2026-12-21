import importlib.util
from pathlib import Path

import numpy as np

# experiments is deliberately not installed as an animagic package.
spec = importlib.util.spec_from_file_location('skintokens_seams', Path(__file__).parents[1]/'experiments/skintokens_seams.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
seam_surface = module.seam_surface


def surface(vertices, faces):
    vertices = np.asarray(vertices, float)
    return seam_surface(vertices, np.asarray(faces), np.ones((len(vertices), 1)))


def test_shared_edge_joins_seam_and_preserves_triangles():
    data, report = surface([[0,0,0],[1,0,0],[0,1,0], [1,0,0],[1,1,0],[0,1,0]], [[0,1,2],[3,4,5]])
    assert report['rigging_vertices'] == 4
    assert report['components_after'] == 1
    assert data['render_to_surface'][1] == data['render_to_surface'][3]
    assert data['render_to_surface'][2] == data['render_to_surface'][5]


def test_point_contact_is_not_a_seam():
    _, report = surface([[0,0,0],[1,0,0],[0,1,0], [0,0,0],[-1,0,0],[0,-1,0]], [[0,1,2],[3,4,5]])
    assert report['rigging_vertices'] == 6
    assert report['components_after'] == 2


def test_opposed_coincident_triangles_remain_separate():
    _, report = surface([[0,0,0],[1,0,0],[0,1,0]]*2, [[0,1,2],[5,4,3]])
    assert report['rigging_vertices'] == 6
    assert report['components_after'] == 2
