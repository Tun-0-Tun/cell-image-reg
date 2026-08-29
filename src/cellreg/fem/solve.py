"""Discrete solution operator G_h of the Navier-Cauchy Dirichlet problem."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .assembly import assemble_stiffness, lame_parameters

__all__ = ["locate_boundary_nodes", "solve_dirichlet", "SOLVERS"]

SOLVERS = ("sparse_direct", "dense_saddle")


def locate_boundary_nodes(
    nodes: np.ndarray, boundary: np.ndarray, tol: float = 1e-8
) -> np.ndarray:
    """Index in ``nodes`` of each point of ``boundary``, in boundary order.

    Raises if any boundary vertex is missing from the mesh, which would mean
    the Dirichlet datum is being applied to the wrong points.
    """
    dist, idx = cKDTree(nodes).query(boundary)
    if np.any(dist > tol):
        n_bad = int((dist > tol).sum())
        raise ValueError(
            f"{n_bad}/{len(boundary)} boundary vertices are not mesh nodes "
            f"(max distance {dist.max():.3e}); the mesher moved the polygon"
        )
    return idx.astype(np.int64)


def solve_dirichlet(
    nodes: np.ndarray,
    triangles: np.ndarray,
    boundary: np.ndarray,
    boundary_values: np.ndarray,
    young: float = 100_000.0,
    poisson: float = 0.4,
    solver: str = "sparse_direct",
) -> np.ndarray:
    """Nodal displacement field for the boundary datum ``boundary_values``.

    Parameters
    ----------
    nodes, triangles
        Mesh, as returned by :func:`cellreg.fem.mesh.mesh_polygon`.
    boundary
        ``(n, 2)`` positions where the datum is prescribed; must be mesh nodes.
    boundary_values
        ``(n, 2)`` prescribed displacement at those positions.
    solver
        ``"sparse_direct"`` eliminates the Dirichlet rows and factorises the
        remaining SPD system.  ``"dense_saddle"`` reproduces the original
        least-squares solve of the Lagrange-multiplier system: same answer,
        two orders of magnitude slower, kept for verification.

    Returns ``(N, 2)`` nodal displacements.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")

    lam, mu = lame_parameters(young, poisson)
    stiffness = assemble_stiffness(nodes, triangles, lam, mu)

    node_idx = locate_boundary_nodes(nodes, boundary)
    dirichlet_dofs = np.concatenate([2 * node_idx, 2 * node_idx + 1])
    dirichlet_vals = np.concatenate([boundary_values[:, 0], boundary_values[:, 1]])

    if solver == "dense_saddle":
        u = _solve_dense_saddle(stiffness, dirichlet_dofs, dirichlet_vals)
    else:
        u = _solve_eliminated(stiffness, dirichlet_dofs, dirichlet_vals)

    return np.column_stack([u[0::2], u[1::2]])


def _solve_eliminated(
    stiffness: csr_matrix, dofs: np.ndarray, values: np.ndarray
) -> np.ndarray:
    n = stiffness.shape[0]
    constrained = np.zeros(n, dtype=bool)
    constrained[dofs] = True
    free = ~constrained

    u = np.zeros(n)
    u[dofs] = values

    # K_ff u_f = -K_fc u_c   (no body force).  Boolean indexing returns columns
    # in ascending dof order, so the constrained values must be taken from the
    # full vector rather than from `values`, whose order is (all x, then all y).
    rhs = -np.asarray(stiffness[free][:, constrained] @ u[constrained])
    k_ff = stiffness[free][:, free].tocsc()
    u[free] = spsolve(k_ff, rhs.ravel())
    return u


def _solve_dense_saddle(
    stiffness: csr_matrix, dofs: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Original formulation: constraints as Lagrange multipliers, dense lstsq."""
    n = stiffness.shape[0]
    m = len(dofs)
    constraint = np.zeros((m, n))
    constraint[np.arange(m), dofs] = 1.0

    system = np.zeros((n + m, n + m))
    system[:n, :n] = stiffness.toarray()
    system[:n, n:] = constraint.T
    system[n:, :n] = constraint

    rhs = np.concatenate([np.zeros(n), values])
    solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
    return solution[:n]
