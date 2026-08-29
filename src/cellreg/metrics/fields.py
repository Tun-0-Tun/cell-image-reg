"""Displacement-field metrics used for the sensitivity study.

The landmark error cannot measure sensitivity to a perturbation of the mask,
because the landmarks do not move when the mask changes.  Sensitivity is
measured directly on the fields: how far the field predicted on a perturbed
mask departs from the field the *same* operator predicts on the clean mask.

All three metrics are numerators of the sensitivity quotient
``||A(u0 + d) - A(u0)|| / ||d||`` for the corresponding norm.
"""

from __future__ import annotations

import numpy as np

__all__ = ["mse", "epe", "jacobian_determinant", "jacobian_det_error", "field_metrics"]


def _check(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"fields must have the same shape, got {a.shape} vs {b.shape}")
    if a.shape[-1] != 2:
        raise ValueError("last axis must be the two displacement components")


def mse(field_a: np.ndarray, field_b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean squared difference of the two fields, summed over components."""
    _check(field_a, field_b)
    diff = field_a - field_b
    per_pixel = diff[..., 0] ** 2 + diff[..., 1] ** 2
    return float(per_pixel[mask].mean() if mask is not None else per_pixel.mean())


def epe(field_a: np.ndarray, field_b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean end-point error: mean length of the difference vector."""
    _check(field_a, field_b)
    per_pixel = np.linalg.norm(field_a - field_b, axis=-1)
    return float(per_pixel[mask].mean() if mask is not None else per_pixel.mean())


def jacobian_determinant(field: np.ndarray) -> np.ndarray:
    """``det(I + grad u)`` of the transformation ``phi(x) = x + u(x)``.

    Accepts ``(H, W, 2)`` or ``(T, H, W, 2)``; the two spatial axes are the
    last two before the component axis.
    """
    ux, uy = field[..., 0], field[..., 1]
    dux_dy, dux_dx = np.gradient(ux, axis=(-2, -1))
    duy_dy, duy_dx = np.gradient(uy, axis=(-2, -1))
    return (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx


def jacobian_det_error(
    field_a: np.ndarray, field_b: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """Mean **absolute** difference of the two Jacobian determinants.

    The paper writes this metric as a signed difference; the implementation it
    describes takes the absolute value, so a change of local area distortion
    never cancels against one of the opposite sign.  See
    docs/paper-todo-answers.md.
    """
    _check(field_a, field_b)
    per_pixel = np.abs(jacobian_determinant(field_a) - jacobian_determinant(field_b))
    return float(per_pixel[mask].mean() if mask is not None else per_pixel.mean())


def field_metrics(
    field_a: np.ndarray, field_b: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    """All three metrics at once.

    ``mask`` restricts the average to a region; ``None`` averages over the whole
    frame, which is what the published numbers do.
    """
    return {
        "mse": mse(field_a, field_b, mask),
        "epe": epe(field_a, field_b, mask),
        "jde": jacobian_det_error(field_a, field_b, mask),
    }
