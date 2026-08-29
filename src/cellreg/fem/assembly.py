"""P1 finite-element assembly for plane-strain linear elasticity.

Degrees of freedom are ordered ``(u_x, u_y)`` per node, so node ``n`` owns rows
``2n`` and ``2n+1``.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

__all__ = ["lame_parameters", "element_stiffness", "assemble_stiffness"]


def lame_parameters(young: float, poisson: float) -> tuple[float, float]:
    """Plane-strain Lame parameters ``(lambda, mu)`` from ``(E, nu)``.

    The solution of the homogeneous Dirichlet problem depends on ``E`` only
    through the ratio ``lambda/mu = 2 nu / (1 - 2 nu)``, so ``E`` cancels and
    only ``nu`` matters.  ``E`` is kept in the signature because it appears in
    the stiffness matrix and therefore in its conditioning.
    """
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    return lam, mu


def element_stiffness(vertices: np.ndarray, lam: float, mu: float) -> np.ndarray:
    """``6x6`` stiffness of one linear triangle (``stima3``).

    ``vertices`` is ``(3, 2)``; the returned matrix acts on
    ``(u_x1, u_y1, u_x2, u_y2, u_x3, u_y3)``.
    """
    # Gradients of the barycentric basis functions.
    lhs = np.vstack([np.ones((1, 3)), vertices.T])
    rhs = np.vstack([np.zeros((1, 2)), np.eye(2)])
    grad = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

    # Strain-displacement matrix.
    strain = np.zeros((3, 6))
    strain[np.ix_([0, 2], [0, 2, 4])] = grad.T
    strain[np.ix_([2, 1], [1, 3, 5])] = grad.T

    # Plane-strain material matrix in Voigt notation.
    material = mu * np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 1.0]]) + lam * np.array(
        [[1.0, 1.0, 0], [1.0, 1.0, 0], [0, 0, 0]]
    )

    area2 = np.linalg.det(np.vstack([np.ones(3), vertices.T]))
    return area2 / 2.0 * strain.T @ material @ strain


def assemble_stiffness(
    nodes: np.ndarray, triangles: np.ndarray, lam: float, mu: float
) -> csr_matrix:
    """Global stiffness matrix, ``(2N, 2N)`` sparse."""
    n_nodes = nodes.shape[0]
    n_tri = triangles.shape[0]

    rows = np.empty(n_tri * 36, dtype=np.int64)
    cols = np.empty(n_tri * 36, dtype=np.int64)
    vals = np.empty(n_tri * 36, dtype=np.float64)

    for t, tri in enumerate(triangles):
        ke = element_stiffness(nodes[tri], lam, mu)
        dofs = np.empty(6, dtype=np.int64)
        dofs[0::2] = 2 * tri
        dofs[1::2] = 2 * tri + 1
        block = slice(t * 36, (t + 1) * 36)
        rows[block] = np.repeat(dofs, 6)
        cols[block] = np.tile(dofs, 6)
        vals[block] = ke.ravel()

    return coo_matrix((vals, (rows, cols)), shape=(2 * n_nodes, 2 * n_nodes)).tocsr()
