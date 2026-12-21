import numpy as np
import pytest
from experiments.anchored_surface_bind import repair


def sample():
    v = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    f = np.array([[0, 1, 2], [0, 2, 3]])
    w = np.array([[1., 0], [.55, .45], [0, 1], [.7, .3]])
    return v, f, w, np.arange(4)


def test_anchors_simplex_and_scale():
    v, f, w, m = sample()
    a, report = repair(v, f, w, m)
    b, _ = repair(v*100, f, w, m)
    np.testing.assert_allclose(a, b)
    np.testing.assert_array_equal(a[[0, 2]], w[[0, 2]])
    np.testing.assert_allclose(a.sum(1), 1)
    assert a.min() >= 0 and report['anchors'] == 2
    assert abs(a[1, 0] - .5) < abs(w[1, 0] - .5)


def test_copies_remain_coupled_and_no_cross_component_leakage():
    v, f, w, _ = sample()
    v = np.vstack([v, v[0], v+np.array([0, 0, .00001])])
    w = np.vstack([w, w[0], np.tile([0., 1.], (4, 1))])
    f = np.vstack([[[4, 1, 2], [4, 2, 3]], f+5])
    m = np.array([0, 1, 2, 3, 0, 4, 5, 6, 7])
    result, _ = repair(v, f, w, m)
    np.testing.assert_array_equal(result[0], result[4])
    np.testing.assert_array_equal(result[5:], w[5:])
    w[4] = [.8, .2]
    with pytest.raises(ValueError, match='disagree'):
        repair(v, f, w, m)


def test_unanchored_component_stays_finite_without_inventing_influences():
    v, f, w, m = sample()
    w = np.c_[np.full((4, 2), .5), np.zeros(4)]
    result, report = repair(v, f, w, m)
    np.testing.assert_allclose(result, w)
    assert report['anchors'] == 0
