"""The FEM operator as used by the experiments: mask pair in, pixel field out."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import griddata

from ..contours.extract import boundary_displacement
from .mesh import mesh_polygon
from .solve import solve_dirichlet

__all__ = ["FEMConfig", "solve_pair", "rasterize_boundary", "sequence_fields"]


@dataclass(frozen=True)
class FEMConfig:
    """Everything the discretisation depends on.

    Defaults are the values used for every number in the paper, recovered from
    the original scripts: ``n_points`` from ``par['pntsN']``, ``young`` and
    ``poisson`` from the call in ``ff_get_shape_one_step``, ``mesh_size`` from
    ``getMesh``.  Only ``poisson`` affects the solution; ``young`` cancels.

    ``raster_bounds`` belongs to the model input rather than to the FEM solve,
    but it rides along here because this object is already threaded through the
    whole pipeline and the two must stay consistent within one experiment.
    """

    n_points: int = 100
    young: float = 100_000.0
    poisson: float = 0.4
    mesh_size: float = 1000.0
    solver: str = "sparse_direct"
    raster_bounds: str = "fixed"  # "fixed" | "legacy"; see rasterize_boundary
    stats: dict = field(default_factory=dict, compare=False, repr=False)

    def to_dict(self) -> dict:
        return {
            "n_points": self.n_points,
            "young": self.young,
            "poisson": self.poisson,
            "mesh_size": self.mesh_size,
            "solver": self.solver,
            "raster_bounds": self.raster_bounds,
        }


def solve_pair(
    mask_domain: np.ndarray,
    mask_target: np.ndarray,
    cfg: FEMConfig | None = None,
    return_boundary: bool = False,
):
    """Dense displacement field on the pixel grid for one pair of masks.

    The elliptic problem is posed on the nucleus of ``mask_domain`` and the
    Dirichlet datum carries its contour onto that of ``mask_target``.

    Returns ``(H, W, 2)`` float32, zero outside the nucleus.  With
    ``return_boundary=True`` also returns the ``(nodes, displacement)`` pair
    that defines the datum, which is what the neural operators take as input.
    """
    cfg = cfg or FEMConfig()
    nodes_b, values_b = boundary_displacement(mask_domain, mask_target, cfg.n_points)

    mesh_nodes, triangles = mesh_polygon(nodes_b, cfg.mesh_size)
    displacement = solve_dirichlet(
        mesh_nodes,
        triangles,
        nodes_b,
        values_b,
        young=cfg.young,
        poisson=cfg.poisson,
        solver=cfg.solver,
    )

    cfg.stats.update(n_nodes=int(mesh_nodes.shape[0]), n_triangles=int(triangles.shape[0]))

    height, width = np.asarray(mask_domain).shape
    field_xy = _interpolate_to_grid(mesh_nodes, displacement, (height, width))

    if return_boundary:
        return field_xy, (nodes_b, values_b)
    return field_xy


def _interpolate_to_grid(
    nodes: np.ndarray, displacement: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Linear interpolation from the mesh onto the pixel grid, 0 outside."""
    height, width = shape
    # The original grid is 1-based, matching the +1 offset in contour_points.
    grid_x, grid_y = np.meshgrid(np.arange(1, width + 1), np.arange(1, height + 1))

    out = np.zeros((height, width, 2), dtype=np.float32)
    for c in range(2):
        finite = ~np.isnan(displacement[:, c])
        values = griddata(
            (nodes[finite, 0], nodes[finite, 1]),
            displacement[finite, c],
            (grid_x, grid_y),
            method="linear",
            fill_value=0.0,
        )
        out[..., c] = np.nan_to_num(values, nan=0.0)
    return out


def rasterize_boundary(
    nodes: np.ndarray, values: np.ndarray, shape: tuple[int, int], bounds: str = "fixed"
) -> np.ndarray:
    """Write the boundary datum into a ``(H, W, 2)`` image, zero elsewhere.

    This is the operator ``R`` of the paper: the support of the result encodes
    the geometry of the contour and its values the Dirichlet data.

    A boundary point is ``(x, y)`` = ``(column, row)`` and is written to
    ``image[y, x]``.

    ``bounds`` selects the range check:

    ``"fixed"``
        ``x < W`` and ``y < H``, which keeps every sample inside the frame.

    ``"legacy"``
        ``x < H`` and ``y < W``, the original code's check, with the two
        dimensions swapped.  On a frame taller than it is wide this discards
        every sample whose row exceeds the width: 25 of 100 on sequence B1 and
        3-8 on B3, which is a third of the perturbation energy on B1.  It is
        kept because the released checkpoints were trained on inputs built this
        way, and evaluating them on corrected inputs would change their
        distribution.  New training should use ``"fixed"``.
    """
    height, width = shape
    if bounds not in ("fixed", "legacy"):
        raise ValueError(f"bounds must be 'fixed' or 'legacy', got {bounds!r}")
    x_limit, y_limit = (width, height) if bounds == "fixed" else (height, width)

    out = np.zeros((height, width, 2), dtype=np.float32)
    for k, (x, y) in enumerate(np.asarray(nodes).astype(int)):
        if 0 <= x < x_limit and 0 <= y < y_limit:
            out[y, x, 0] = values[k, 0]
            out[y, x, 1] = values[k, 1]
    return out


def sequence_fields(
    masks: np.ndarray, cfg: FEMConfig | None = None, progress: bool = False
) -> np.ndarray:
    """FEM fields for every consecutive pair of a sequence.

    Returns ``(T-1, H, W, 2)``: entry ``t`` is the field on the nucleus of
    frame ``t+1`` that maps it onto frame ``t``.  This is the stack the
    landmark evaluation composes backwards over the sequence.
    """
    cfg = cfg or FEMConfig()
    frames = len(masks)
    iterator = range(frames - 1)
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc="FEM fields", leave=False)

    return np.stack([solve_pair(masks[t + 1], masks[t], cfg) for t in iterator])
