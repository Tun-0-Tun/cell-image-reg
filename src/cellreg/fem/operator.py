"""The FEM operator as used by the experiments: mask pair in, pixel field out."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import griddata

from ..contours.extract import boundary_displacement
from .mesh import mesh_frame_exterior, mesh_polygon
from .solve import solve_dirichlet

__all__ = [
    "FEMConfig",
    "solve_pair",
    "smooth_boundary",
    "truncate_modes",
    "rasterize_boundary",
    "sequence_fields",
]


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
    #: What the pixel field is outside the nucleus.  ``"none"``: whatever the
    #: Delaunay interpolation of the interior mesh gives (0 beyond its convex
    #: hull), a jump at the contour.  ``"elastic"``: the Navier-Cauchy solution
    #: on the rest of the frame, equal to the datum on the contour and to 0 on
    #: the frame edge, so the field is continuous.  Inside the nucleus the two
    #: agree; only the training targets change.
    extension: str = "none"  # "none" | "elastic"
    frame_mesh_size: float = 20.0  # element size at the frame edge, "elastic" only
    #: Keep only Fourier harmonics 0..M of the Dirichlet datum along the closed
    #: contour before solving (the FEM-S(M) baseline); ``None`` keeps all.
    boundary_harmonics: int | None = None
    stats: dict = field(default_factory=dict, compare=False, repr=False)

    def to_dict(self) -> dict:
        return {
            "n_points": self.n_points,
            "young": self.young,
            "poisson": self.poisson,
            "mesh_size": self.mesh_size,
            "solver": self.solver,
            "raster_bounds": self.raster_bounds,
            "extension": self.extension,
            "frame_mesh_size": self.frame_mesh_size,
            "boundary_harmonics": self.boundary_harmonics,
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
    values_b = smooth_boundary(values_b, cfg.boundary_harmonics)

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
    if cfg.extension == "elastic":
        field_xy = _elastic_field(mesh_nodes, triangles, displacement, nodes_b, values_b,
                                  (height, width), cfg)
    elif cfg.extension == "none":
        field_xy = _interpolate_to_grid(mesh_nodes, displacement, (height, width))
    else:
        raise ValueError(f"extension must be 'none' or 'elastic', got {cfg.extension!r}")

    if return_boundary:
        return field_xy, (nodes_b, values_b)
    return field_xy


def smooth_boundary(values: np.ndarray, harmonics: int | None) -> np.ndarray:
    """Keep harmonics 0..``harmonics`` of the Dirichlet datum along the closed contour.

    The contour samples are uniform in arc length and the contour is closed, so
    the datum is a periodic function of the sample index; this low-pass filters
    segmentation noise in the datum itself, before the solve, and so cannot put
    Gibbs ripples inside the domain the way truncating the field does.
    """
    if harmonics is None:
        return values
    spec = np.fft.rfft(values, axis=0)
    spec[harmonics + 1 :] = 0
    return np.fft.irfft(spec, n=len(values), axis=0)


def truncate_modes(field: np.ndarray, modes: int | None) -> np.ndarray:
    """Keep the lowest Fourier modes of a ``(H, W, 2)`` field, as neuralop 0.2.0 SpectralConv2d.

    There ``half = modes // 2``; along the full axis the slices ``[:half]`` and
    ``[-half:]`` are kept, along the rfft axis ``[:half]`` (no +1).  Neither FNO
    nor U-NO here uses domain padding.  This is the FEM-T(K) baseline: a network
    that learned FEM exactly but sees only K modes.
    """
    if modes is None:
        return field
    half = modes // 2
    spec = np.fft.rfft2(field, axes=(0, 1))
    keep = np.zeros(spec.shape[:2], dtype=bool)
    keep[:half, :half] = True
    keep[-half:, :half] = True
    spec[~keep] = 0
    return np.fft.irfft2(spec, s=field.shape[:2], axes=(0, 1)).astype(field.dtype)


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


def _on_triangles(nodes, triangles, values, grid_x, grid_y) -> np.ndarray:
    """P1 interpolation on the mesh triangles themselves; NaN where no triangle covers a pixel."""
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    tri = Triangulation(nodes[:, 0], nodes[:, 1], triangles)
    return np.stack(
        [LinearTriInterpolator(tri, values[:, c])(grid_x, grid_y).filled(np.nan) for c in range(2)],
        axis=-1,
    )


def _elastic_field(nodes, triangles, displacement, nodes_b, values_b, shape, cfg) -> np.ndarray:
    """Interior solution plus the elastic solution on the rest of the frame.

    The exterior problem has the contour datum on the inner boundary and 0 on the
    frame edge (so the field is also periodic for the FFT).  Because the contour
    carries a Dirichlet condition the two problems decouple and the interior is
    untouched.  Pixels the triangles do not cover (exactly on an edge) take the
    nearest covered pixel.
    """
    from scipy import ndimage

    height, width = shape
    grid_x, grid_y = np.meshgrid(np.arange(1, width + 1), np.arange(1, height + 1))

    ext_nodes, ext_tri = mesh_frame_exterior(nodes_b, shape, cfg.frame_mesh_size)
    on_edge = (
        (ext_nodes[:, 0] == 1) | (ext_nodes[:, 0] == width)
        | (ext_nodes[:, 1] == 1) | (ext_nodes[:, 1] == height)
    )
    edge = ext_nodes[on_edge]
    ext_u = solve_dirichlet(
        ext_nodes, ext_tri,
        np.vstack([nodes_b, edge]), np.vstack([values_b, np.zeros_like(edge)]),
        young=cfg.young, poisson=cfg.poisson, solver=cfg.solver,
    )

    inside = _on_triangles(nodes, triangles, displacement, grid_x, grid_y)
    outside = _on_triangles(ext_nodes, ext_tri, ext_u, grid_x, grid_y)
    out = np.where(np.isnan(inside), outside, inside)

    missing = np.isnan(out).any(axis=-1)
    if missing.any():
        _, (iy, ix) = ndimage.distance_transform_edt(missing, return_indices=True)
        out = out[iy, ix]
    return out.astype(np.float32)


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
