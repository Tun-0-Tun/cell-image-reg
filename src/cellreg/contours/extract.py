"""From a binary nucleus mask to the Dirichlet datum of the elasticity problem.

The chain is

    mask  ->  contour image  ->  ordered contour points  ->  arc-length resample
          ->  correspondence between two contours  ->  boundary displacement u0

and it reproduces the original pipeline exactly, including its two conventions
that are easy to get wrong:

* points are ``(x, y)`` = ``(column, row)``, not ``(row, col)``;
* the contour is re-parameterised so that it starts at the sample whose polar
  angle about the centroid first falls in ``(0, 0.1)`` radians, and runs
  counter-clockwise.  This is what makes the index ``i`` of two contours
  comparable at all.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree

from .chain_code import trace_boundary

__all__ = [
    "contour_image",
    "contour_points",
    "resample_contour",
    "match_contours",
    "boundary_displacement",
]


def contour_image(mask: np.ndarray) -> np.ndarray:
    """One-pixel-wide inner boundary of ``mask``, as a ``uint8`` image.

    Reproduces the original: the mask is inverted, eroded with a 4-connected
    cross, and the difference is taken.  Because of the inversion the resulting
    ring lies just *outside* the nucleus.
    """
    import cv2

    binary = (np.asarray(mask) > 0).astype(np.uint8)
    inverted = 1 - binary
    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    eroded = cv2.erode(inverted, kernel, iterations=1)
    return (inverted - eroded).astype(np.uint8)


def contour_points(contour_img: np.ndarray, n_points: int = 0) -> np.ndarray:
    """Ordered contour samples as ``(n, 2)`` array of ``(x, y)``.

    ``n_points == 0`` returns every traced pixel; otherwise the contour is
    resampled to ``n_points`` points spaced uniformly in arc length.
    """
    _, traced = trace_boundary(contour_img, 8, 0)
    pts = np.asarray(traced)
    # trace_boundary yields (row, col); flip to (x, y), reverse to run
    # counter-clockwise, and drop the two pixels that close the loop.
    pts = pts[:, ::-1][::-1][2:]

    x = pts[:, 0].astype(float) + 1.0
    y = pts[:, 1].astype(float) + 1.0
    xc, yc = x.mean(), y.mean()

    angle = np.arctan2(y - yc, x - xc)
    radius = np.hypot(x - xc, y - yc)

    # Force a consistent orientation.
    if (angle[1] - angle[0] < 0 and angle[0] * angle[1] > 0) or (
        angle[0] * angle[1] < 0 and angle[0] < 0
    ):
        angle = np.flip(angle)
        radius = np.flip(radius)

    # Rotate the parameterisation to a reproducible starting point.
    candidates = np.where((angle > 0) & (angle < 0.1))[0]
    if len(candidates) == 0:
        raise ValueError("no contour sample with polar angle in (0, 0.1); contour too coarse?")
    shift = candidates[0]
    angle = np.roll(angle, -shift)
    radius = np.roll(radius, -shift)

    pts = np.stack([radius * np.cos(angle) + xc, radius * np.sin(angle) + yc], axis=1)
    return resample_contour(pts, n_points) if n_points > 0 else pts


def resample_contour(points: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a closed polyline to ``n_points`` samples uniform in arc length."""
    closed = np.vstack([points, points[0]])
    steps = np.sqrt((np.diff(closed, axis=0) ** 2).sum(axis=1))
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    fx = interp1d(arc, closed[:, 0], kind="linear")
    fy = interp1d(arc, closed[:, 1], kind="linear")
    t = np.linspace(0, arc[-1], n_points + 1)
    return np.column_stack([fx(t), fy(t)])[:-1]


def match_contours(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """For each point of ``source``, its nearest neighbour in ``target``."""
    _, idx = cKDTree(target).query(source)
    return target[idx]


def boundary_displacement(
    mask_domain: np.ndarray, mask_target: np.ndarray, n_points: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Dirichlet datum for the pair ``(mask_domain, mask_target)``.

    The elasticity problem is posed on the nucleus outlined by ``mask_domain``:
    its contour is sampled at ``n_points`` points, and each sample is displaced
    onto its nearest point of the *full-resolution* contour of ``mask_target``.

    Returns ``(nodes, displacement)``, both ``(n_points, 2)`` in ``(x, y)``:
    the boundary sample positions and the displacement prescribed there.

    Note the direction.  In the original code the domain is the *second* frame
    of a pair and the target is the first, so the field is the backward map
    from frame ``j`` onto frame ``i``.  :func:`cellreg.fem.operator.solve_pair`
    keeps that convention.
    """
    domain = contour_points(contour_image(mask_domain), n_points)
    target_full = contour_points(contour_image(mask_target), 0)
    matched = match_contours(domain, target_full)
    return domain, matched - domain
