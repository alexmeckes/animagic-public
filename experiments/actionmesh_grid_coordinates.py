"""Correct the vendored TripoSG flash extractor's nominal-grid readout.

This affine mapping changes coordinates only, never geometry connectivity or
latents. Keep it opt-in until the upstream extractor is independently patched.
"""
import numpy as np


def grid_resolutions(depth=9, minimum=63, mini_grid=4):
    size = 2 ** depth
    levels = [size] if size < minimum else []
    while size >= minimum:
        levels.append(size)
        size //= 2
    levels.reverse()
    first = round(levels[0] / mini_grid) * mini_grid - 1
    if first < 1:
        raise ValueError('Grid too small')
    return [first * 2 ** i for i in range(len(levels))]


def correct_native(vertices, depth=9, bounds=(-1.005,)*3+(1.005,)*3):
    lower = np.asarray(bounds[:3], dtype=np.float64)
    return (np.asarray(vertices, dtype=np.float64)-lower) * (2**depth/grid_resolutions(depth)[-1]) + lower


def correct_export(vertices, depth=9):
    native = np.asarray(vertices)[:, [1, 2, 0]].copy()
    native[:, 2] *= -1
    native = correct_native(native, depth)
    result = native[:, [2, 0, 1]].copy()
    result[:, 0] *= -1
    return result.astype(np.float32)


if __name__ == '__main__':
    # Fractional cell coordinates, unequal bounds, several depths. No fitted mesh.
    rng = np.random.default_rng(912)
    for depth in (6, 7, 8, 9, 10):
        cells = grid_resolutions(depth)[-1]
        idx = rng.uniform(0, cells, (100, 3))
        lo, hi = np.array([-1., -2., -3.]), np.array([2., 3., 4.])
        raw = idx/(2**depth)*(hi-lo)+lo
        expected = idx/cells*(hi-lo)+lo
        np.testing.assert_allclose(correct_native(raw, depth, (*lo, *hi)), expected, atol=1e-14)
    assert grid_resolutions(9) == [63, 126, 252, 504]
    print('Grid-coordinate mapping controls passed; depth9 has 504 cells.')
