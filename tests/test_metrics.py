from __future__ import annotations

import numpy as np
import pytest

from cellreg.metrics.fields import epe, field_metrics, jacobian_det_error, jacobian_determinant, mse
from cellreg.metrics.landmarks import compose_backward, landmark_error_curve, warp_points
from cellreg.metrics.stats import compare_paired, holm_correct


# ------------------------------------------------------------------ fields
def test_identical_fields_have_zero_metrics():
    rng = np.random.default_rng(0)
    field = rng.normal(size=(3, 12, 14, 2))
    assert field_metrics(field, field) == pytest.approx({"mse": 0.0, "epe": 0.0, "jde": 0.0})


def test_mse_and_epe_of_a_constant_offset():
    a = np.zeros((8, 9, 2))
    b = np.zeros((8, 9, 2))
    b[..., 0] = 3.0
    b[..., 1] = 4.0
    assert epe(a, b) == pytest.approx(5.0)  # 3-4-5 triangle
    assert mse(a, b) == pytest.approx(25.0)


def test_jacobian_of_a_uniform_scaling():
    """phi(x) = 1.1 x has u = 0.1 x, so det(I + grad u) = 1.21."""
    height, width = 30, 30
    yy, xx = np.mgrid[0:height, 0:width].astype(float)
    field = np.stack([0.1 * xx, 0.1 * yy], axis=-1)
    interior = jacobian_determinant(field)[2:-2, 2:-2]
    assert interior == pytest.approx(1.21, abs=1e-9)


def test_jacobian_error_is_absolute_not_signed():
    """Opposite-signed changes must not cancel; this is what the code does."""
    height, width = 20, 20
    yy, xx = np.mgrid[0:height, 0:width].astype(float)
    zero = np.zeros((height, width, 2))
    expand = np.stack([0.1 * xx, 0.1 * yy], axis=-1)
    shrink = -expand

    inner = (slice(2, -2), slice(2, -2))
    a = jacobian_det_error(expand[inner], zero[inner])
    b = jacobian_det_error(shrink[inner], zero[inner])
    assert a > 0 and b > 0
    # A signed mean would give roughly a - b == 0 for these two; absolute does not.
    assert jacobian_det_error(expand[inner], shrink[inner]) == pytest.approx(a + b, rel=1e-6)


def test_mask_restricts_the_average():
    a = np.zeros((6, 6, 2))
    b = np.zeros((6, 6, 2))
    b[:3, :, 0] = 2.0
    region = np.zeros((6, 6), dtype=bool)
    region[:3] = True
    assert epe(a, b) == pytest.approx(1.0)  # half the frame moved by 2
    assert epe(a, b, mask=region) == pytest.approx(2.0)


# --------------------------------------------------------------- landmarks
def test_warp_points_applies_the_field():
    field = np.zeros((20, 20, 2))
    field[..., 0] = 1.5
    field[..., 1] = -2.0
    points = np.array([[5.0, 5.0], [10.0, 12.0]])
    warped = warp_points(points, field)
    assert warped == pytest.approx(points + np.array([1.5, -2.0]))


def test_warp_points_leaves_out_of_frame_points_alone():
    field = np.ones((10, 10, 2))
    points = np.array([[-5.0, 3.0], [3.0, 3.0]])
    warped = warp_points(points, field)
    assert warped[0].tolist() == [-5.0, 3.0]
    assert warped[1] == pytest.approx([4.0, 4.0])


def test_compose_backward_undoes_a_known_drift():
    """Frames drifting by a constant amount register back onto frame 0."""
    n_frames, height, width = 5, 40, 40
    drift = np.array([1.0, 0.5])
    points = np.stack([np.array([[20.0, 20.0]]) + t * drift for t in range(n_frames)])
    # field[t] maps frame t+1 back onto frame t, so it is -drift everywhere.
    fields = np.zeros((n_frames, height, width, 2))
    fields[..., 0] = -drift[0]
    fields[..., 1] = -drift[1]

    registered = compose_backward(points, fields)
    curve = landmark_error_curve(registered)
    assert curve == pytest.approx(np.zeros(n_frames), abs=1e-6)


def test_error_curve_starts_at_zero():
    registered = np.random.default_rng(0).normal(size=(6, 10, 2))
    assert landmark_error_curve(registered)[0] == pytest.approx(0.0)


# ------------------------------------------------------------------- stats
def test_identical_errors_are_not_significant():
    values = np.linspace(1, 2, 30)
    result = compare_paired(values, values.copy())
    assert result.mean_difference == pytest.approx(0.0)
    assert result.p_value == 1.0
    assert not result.significant
    assert result.interpretation() == "statistically comparable"


def test_a_consistent_offset_is_detected():
    rng = np.random.default_rng(0)
    base = rng.normal(size=60)
    # A noisy offset, so the bootstrap of the mean difference is non-degenerate.
    offset = 0.5 + 0.1 * rng.normal(size=60)
    result = compare_paired(base + offset, base, name_a="a", name_b="b")
    assert result.mean_difference == pytest.approx(offset.mean(), abs=1e-9)
    assert result.p_value < 1e-6
    assert result.ci_low < result.mean_difference < result.ci_high
    assert "significantly higher" in result.interpretation()


def test_a_constant_difference_gives_a_degenerate_interval():
    """Every resample has the same mean, so the bootstrap interval collapses."""
    base = np.linspace(0, 1, 40)
    result = compare_paired(base + 0.5, base)
    assert result.ci_low == pytest.approx(0.5)
    assert result.ci_high == pytest.approx(0.5)


def test_holm_is_monotone_and_never_shrinks_p():
    rng = np.random.default_rng(1)
    base = rng.normal(size=50)
    comparisons = [
        compare_paired(base + shift, base, name_a="x", name_b=f"y{i}")
        for i, shift in enumerate((0.001, 0.5, 1.0))
    ]
    holm_correct(comparisons)
    for c in comparisons:
        assert c.p_adjusted >= c.p_value
    ordered = sorted(comparisons, key=lambda c: c.p_value)
    adjusted = [c.p_adjusted for c in ordered]
    assert adjusted == sorted(adjusted)
