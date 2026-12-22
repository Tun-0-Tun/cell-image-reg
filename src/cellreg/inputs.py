"""Network inputs built from a Dirichlet datum: in the frame, or on a canonical grid.

The published models see the rasterised datum on the full frame (two channels).
The synthetic-training experiment adds two options, used the same way in
training (``PairDataset``) and in evaluation (``model_sequence_fields``) so the
two never drift apart:

* a third channel with the signed distance to the contour (positive inside, in
  frame pixels / ``SDF_SCALE``), which tells the network where the domain is
  everywhere, not only on the 100 boundary pixels;
* a canonical grid: a ``CANON_SPAN``-pixel window centred on the contour,
  resampled to ``grid x grid``.  The scale is the same for every nucleus, so a
  displacement of one pixel means the same thing in every pair; the window fits
  the largest nucleus (radius ~160 px) with a margin.  Displacements are
  scaled into grid pixels on the way in and back on the way out.

The distance is computed from the polygon through the datum's own nodes, not
from a mask, so training and evaluation build it identically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fem.operator import rasterize_boundary

__all__ = ["SDF_SCALE", "CANON_SPAN", "Window", "make_input", "field_to_grid", "field_from_grid"]

SDF_SCALE = 100.0
CANON_SPAN = 384


@dataclass(frozen=True)
class Window:
    """Frame <-> grid map: grid pixel ``p`` has its centre at frame ``x0 + (p + .5) / scale - .5``."""

    x0: float
    y0: float
    scale: float  # grid pixels per frame pixel

    @classmethod
    def around(cls, nodes: np.ndarray, grid: int) -> Window:
        centre = np.asarray(nodes, dtype=float).mean(axis=0)
        return cls(centre[0] - CANON_SPAN / 2, centre[1] - CANON_SPAN / 2, grid / CANON_SPAN)

    def to_grid(self, xy: np.ndarray) -> np.ndarray:
        return (np.asarray(xy, dtype=float) + 0.5 - (self.x0, self.y0)) * self.scale - 0.5

    def from_grid(self, xy: np.ndarray) -> np.ndarray:
        return (np.asarray(xy, dtype=float) + 0.5) / self.scale - 0.5 + (self.x0, self.y0)


def _sdf(nodes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt
    from skimage.draw import polygon2mask

    inside = polygon2mask(shape, np.asarray(nodes)[:, ::-1])
    return (distance_transform_edt(inside) - distance_transform_edt(~inside)).astype(np.float32)


def make_input(
    nodes: np.ndarray,
    values: np.ndarray,
    shape: tuple[int, int],
    bounds: str = "fixed",
    with_sdf: bool = False,
    grid: int = 0,
) -> tuple[np.ndarray, Window | None]:
    """``(C, h, w)`` float32 input, and the window when ``grid`` is set."""
    window = None
    if grid:
        window = Window.around(nodes, grid)
        nodes, values, shape = window.to_grid(nodes), np.asarray(values) * window.scale, (grid, grid)
    image = rasterize_boundary(nodes, values, shape, bounds)
    channels = [image[..., 0], image[..., 1]]
    if with_sdf:
        distance = _sdf(nodes, shape)
        if window is not None:
            distance = distance / window.scale  # back to frame pixels
        channels.append(distance / SDF_SCALE)
    return np.stack(channels).astype(np.float32), window


def _sample(field: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    return np.stack(
        [map_coordinates(field[..., c], [rows, cols], order=1, cval=0.0) for c in range(2)],
        axis=-1,
    )


def field_to_grid(field: np.ndarray, window: Window, grid: int) -> np.ndarray:
    """A frame field ``(H, W, 2)`` on the canonical grid, in grid pixels."""
    p = np.arange(grid, dtype=float)
    cols, rows = np.meshgrid(p, p)
    xy = window.from_grid(np.stack([cols.ravel(), rows.ravel()], axis=1))
    out = _sample(np.asarray(field, dtype=np.float32), xy[:, 1], xy[:, 0])
    return (out * window.scale).reshape(grid, grid, 2).astype(np.float32)


def field_from_grid(field: np.ndarray, window: Window, shape: tuple[int, int]) -> np.ndarray:
    """A canonical-grid field back on the frame, in frame pixels; zero outside the window."""
    height, width = shape
    cols, rows = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    xy = window.to_grid(np.stack([cols.ravel(), rows.ravel()], axis=1))
    out = _sample(np.asarray(field, dtype=np.float32), xy[:, 1], xy[:, 0])
    return (out / window.scale).reshape(height, width, 2).astype(np.float32)
