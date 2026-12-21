from types import SimpleNamespace
import numpy as np
import pytest
from experiments.skintokens_correspondence import correspondence


def fixture(merged=False):
    v=np.array([[0.,0,0],[1,0,0],[1,1,0],[0,0,0],[1,1,0],[0,1,0]])
    joints=np.array([[0.,0,0],[1,0,0],[0,1,0]])
    raw={'vertices':v,'faces':np.array([[0,1,2],[3,4,5]]),'joints':joints}
    permutation=np.array([5,4,3,2,1,0]);inverse=np.argsort(permutation)
    export=v[permutation];faces=inverse[raw['faces']][::-1]
    if merged:export=v[[0,1,2,5]];faces=np.array([[0,1,2],[0,2,3]])
    rig=SimpleNamespace(bone_names=['bone_0','bone_1','bone_2'],heads=joints,arm_to_world=lambda x:x,verts_world=export,faces=faces,diag=2.)
    return raw,rig,permutation


def test_triangle_corners_resolve_identical_position_seam_copies():
    raw,rig,permutation=fixture();_,mapping,_,report=correspondence(raw,rig)
    assert np.array_equal(mapping,permutation)
    assert report['triangle_bijection'] and report['source_rows_covered']==6
    # Different seam-copy weights remain distinguishable despite identical positions.
    weights=np.arange(6);assert np.array_equal(weights[mapping],weights[permutation])


def test_merged_seam_rows_are_rejected():
    raw,rig,_=fixture(merged=True)
    with pytest.raises(ValueError,match='merged distinct'):correspondence(raw,rig)


def test_changed_export_surface_is_rejected():
    raw,rig,_=fixture();rig.verts_world=rig.verts_world.copy();rig.verts_world[0,2]=.01
    with pytest.raises(ValueError,match='does not align'):correspondence(raw,rig)
