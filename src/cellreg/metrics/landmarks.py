"""Registration accuracy on the laser-etched landmarks.

The landmarks are the only ground truth in the study: they are annotated on the
images and are independent of both operators.  A frame's landmarks are carried
back to the reference frame by composing the predicted fields, and the error is
their mean Euclidean distance to the reference positions.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "warp_points",
    "compose_backward",
    "landmark_error_curve",
    "evaluate_sequence",
    "POINT_KINDS",
]

#: Inner intersections, boundary endpoints, points along the lines.
POINT_KINDS = ("I", "B", "L")


def warp_points(points: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Displace ``points`` (``(n, 2)``, in ``(x, y)``) by ``field`` (``(H, W, 2)``).

    The field is sampled bilinearly at each point.  Points outside the frame are
    left where they are, as in the original implementation.
    """
    from scipy.ndimage import map_coordinates

    height, width = field.shape[:2]
    x, y = points[:, 0], points[:, 1]
    valid = (x > 0) & (y > 0) & (x < width) & (y < height) & ~np.isnan(x) & ~np.isnan(y)

    out = points.copy()
    if not valid.any():
        return out

    coords = np.vstack([y[valid], x[valid]])  # map_coordinates wants (row, col)
    for c in range(2):
        shift = map_coordinates(field[..., c], coords, order=1, mode="nearest")
        out[valid, c] += shift
    return out


def compose_backward(points: np.ndarray, fields: np.ndarray) -> np.ndarray:
    """Carry every frame's landmarks back to the reference frame.

    ``points`` is ``(T, n, 2)`` and ``fields`` is ``(T, H, W, 2)`` where
    ``fields[t]`` maps frame ``t+1`` onto frame ``t``.  The landmarks of frame
    ``t`` are warped by ``fields[t], fields[t-1], ..., fields[0]`` in turn.

    All frames are pushed through together, exactly as the original does, so
    that a landmark leaving the frame is treated identically.
    """
    n_frames = len(points)
    accumulated = np.empty((0, 2))
    for t in range(n_frames - 1, -1, -1):
        accumulated = np.concatenate([accumulated, points[t]], axis=0)
        accumulated = warp_points(accumulated, fields[t])

    registered = points.copy().astype(float)
    for t in range(n_frames - 1, -1, -1):
        registered[t] = accumulated[: len(points[t])]
        accumulated = accumulated[len(points[t]) :]
    return registered


def landmark_error_curve(registered: np.ndarray) -> np.ndarray:
    """Per-frame mean distance to the registered reference frame, ``(T,)``."""
    reference = registered[0][None]
    return np.linalg.norm(registered - reference, axis=2).mean(axis=1)


def evaluate_sequence(
    landmarks: dict[str, np.ndarray], fields: np.ndarray
) -> dict[str, np.ndarray]:
    """Per-frame error curves for the three point categories.

    ``landmarks`` maps ``"I"``/``"B"``/``"L"`` to ``(T, n, 2)`` arrays and
    ``fields`` is ``(T, H, W, 2)``.  Returns one curve per category.
    """
    n_frames = min(len(fields), *(len(v) for v in landmarks.values()))
    return {
        kind: landmark_error_curve(compose_backward(landmarks[kind][:n_frames], fields[:n_frames]))
        for kind in POINT_KINDS
        if kind in landmarks
    }
