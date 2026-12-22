"""The canonical grid must hand a field back where it took it from."""

import numpy as np

from cellreg.inputs import CANON_SPAN, field_from_grid, field_to_grid, make_input


def test_canonical_round_trip_and_scaling():
    height, width = 300, 260
    theta = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    nodes = np.stack([130 + 90 * np.cos(theta), 150 + 110 * np.sin(theta)], axis=1)
    values = np.tile([3.0, -1.5], (100, 1))

    built, window = make_input(nodes, values, (height, width), with_sdf=True, grid=128)
    assert built.shape == (3, 128, 128)
    assert np.isclose(window.scale, 128 / CANON_SPAN)
    # displacements are carried in grid pixels
    assert np.isclose(np.abs(built[0]).max(), 3.0 * window.scale)
    # signed distance in frame px / 100: positive at the centre, about the minor radius
    assert 0.8 < built[2, 64, 64] < 1.0

    rows, cols = np.mgrid[0:height, 0:width]
    field = np.stack([0.02 * cols + 1.0, -0.01 * rows], axis=-1).astype(np.float32)
    back = field_from_grid(field_to_grid(field, window, 128), window, (height, width))
    inside = (((cols - 130) / 90) ** 2 + ((rows - 150) / 110) ** 2) < 0.9
    assert np.abs(back - field)[inside].max() < 0.05
