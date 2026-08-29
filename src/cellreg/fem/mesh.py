"""Triangulation of the nucleus interior."""

from __future__ import annotations

import contextlib
import io

import numpy as np

__all__ = ["mesh_polygon", "MeshStats"]


class MeshStats(dict):
    """Mesh size record, kept next to solved fields for the paper's method section."""


def mesh_polygon(
    boundary: np.ndarray, mesh_size: float = 1000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the polygon whose vertices are ``boundary`` (``(n, 2)``).

    Returns ``(nodes, triangles)`` with ``nodes`` of shape ``(N, 2)`` and
    ``triangles`` of shape ``(M, 3)``.  The polygon vertices come back first and
    unchanged, which is what lets the Dirichlet nodes be identified by position.

    ``mesh_size`` is gmsh's target element size.  The original code passes 1000,
    far larger than the nucleus, so gmsh falls back on the spacing of the
    polygon vertices; the default is kept for bit-comparability.
    """
    import pygmsh

    # gmsh chatters on stdout; keep the logs readable.
    with contextlib.redirect_stdout(io.StringIO()):
        with pygmsh.geo.Geometry() as geom:
            geom.add_polygon(np.asarray(boundary, dtype=float), mesh_size=mesh_size)
            mesh = geom.generate_mesh()
            nodes = np.asarray(mesh.points)[:, :2]
            triangles = np.asarray(mesh.cells_dict["triangle"], dtype=np.int64)

    return nodes, triangles
