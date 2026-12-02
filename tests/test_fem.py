"""The FEM operator: does it solve the equation it claims to solve."""

from __future__ import annotations

import numpy as np
import pytest

from cellreg.contours.extract import boundary_displacement, contour_image, contour_points
from cellreg.fem.assembly import assemble_stiffness, element_stiffness, lame_parameters
from cellreg.fem.mesh import mesh_polygon
from cellreg.fem.operator import FEMConfig, rasterize_boundary, solve_pair
from cellreg.fem.solve import locate_boundary_nodes, solve_dirichlet


def test_lame_ratio_depends_only_on_poisson():
    lam1, mu1 = lame_parameters(1.0, 0.4)
    lam2, mu2 = lame_parameters(1e6, 0.4)
    assert lam1 / mu1 == pytest.approx(lam2 / mu2)
    assert lam1 / mu1 == pytest.approx(2 * 0.4 / (1 - 2 * 0.4))


def test_element_stiffness_is_symmetric_with_rigid_kernel():
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    ke = element_stiffness(vertices, *lame_parameters(1.0, 0.3))
    assert np.allclose(ke, ke.T)

    # Rigid motions carry no strain energy: translations and infinitesimal rotation.
    translate_x = np.array([1.0, 0, 1.0, 0, 1.0, 0])
    translate_y = np.array([0, 1.0, 0, 1.0, 0, 1.0])
    rotate = np.array([-v[1] if i % 2 == 0 else v[0] for v in vertices for i in range(2)])
    for mode in (translate_x, translate_y, rotate):
        assert abs(mode @ ke @ mode) < 1e-10


def test_stiffness_assembly_is_symmetric_positive_semidefinite(disk_mask):
    boundary = contour_points(contour_image(disk_mask), 40)
    nodes, triangles = mesh_polygon(boundary)
    k = assemble_stiffness(nodes, triangles, *lame_parameters(1.0, 0.3))
    dense = k.toarray()
    assert np.allclose(dense, dense.T, atol=1e-8)
    assert np.linalg.eigvalsh(dense).min() > -1e-6


def test_boundary_nodes_are_found(disk_mask):
    boundary = contour_points(contour_image(disk_mask), 40)
    nodes, _ = mesh_polygon(boundary)
    idx = locate_boundary_nodes(nodes, boundary)
    assert len(idx) == len(boundary)
    assert np.allclose(nodes[idx], boundary)


def test_dirichlet_data_are_reproduced_exactly(disk_mask):
    """The solution must interpolate its own boundary condition."""
    boundary = contour_points(contour_image(disk_mask), 40)
    values = np.stack([0.3 * np.ones(len(boundary)), -0.2 * np.ones(len(boundary))], axis=1)
    nodes, triangles = mesh_polygon(boundary)
    u = solve_dirichlet(nodes, triangles, boundary, values)
    idx = locate_boundary_nodes(nodes, boundary)
    assert np.allclose(u[idx], values, atol=1e-9)


def test_constant_boundary_data_give_a_constant_field(disk_mask):
    """A rigid translation of the boundary translates the whole nucleus."""
    boundary = contour_points(contour_image(disk_mask), 40)
    shift = np.array([0.7, -0.4])
    values = np.tile(shift, (len(boundary), 1))
    nodes, triangles = mesh_polygon(boundary)
    u = solve_dirichlet(nodes, triangles, boundary, values)
    assert np.allclose(u, shift, atol=1e-6)


def test_solution_is_linear_in_the_boundary_datum(disk_mask):
    """G_h is a linear operator; the learned surrogates are not."""
    boundary = contour_points(contour_image(disk_mask), 40)
    nodes, triangles = mesh_polygon(boundary)
    rng = np.random.default_rng(0)
    a = rng.normal(scale=0.5, size=(len(boundary), 2))
    b = rng.normal(scale=0.5, size=(len(boundary), 2))

    ua = solve_dirichlet(nodes, triangles, boundary, a)
    ub = solve_dirichlet(nodes, triangles, boundary, b)
    uab = solve_dirichlet(nodes, triangles, boundary, 2.0 * a - 3.0 * b)
    assert np.allclose(uab, 2.0 * ua - 3.0 * ub, atol=1e-6)


def test_both_solvers_agree(disk_mask):
    """sparse_direct is the fast path; dense_saddle reproduces the original."""
    boundary = contour_points(contour_image(disk_mask), 40)
    nodes, triangles = mesh_polygon(boundary)
    rng = np.random.default_rng(1)
    values = rng.normal(scale=0.5, size=(len(boundary), 2))

    fast = solve_dirichlet(nodes, triangles, boundary, values, solver="sparse_direct")
    slow = solve_dirichlet(nodes, triangles, boundary, values, solver="dense_saddle")
    assert np.abs(fast - slow).max() < 1e-4


def test_solve_pair_returns_a_pixel_field(disk_mask, ellipse_mask):
    cfg = FEMConfig(n_points=40)
    field, (nodes, values) = solve_pair(ellipse_mask, disk_mask, cfg, return_boundary=True)
    assert field.shape == (*disk_mask.shape, 2)
    assert np.isfinite(field).all()
    assert nodes.shape == values.shape == (40, 2)
    # The field is supported on the nucleus, not on the whole frame.
    assert np.abs(field[0, 0]).sum() == 0.0
    assert np.abs(field).max() > 0.0


def test_rasterize_boundary_places_values_at_contour_pixels():
    nodes = np.array([[3.0, 5.0], [7.0, 2.0]])
    values = np.array([[1.5, -0.5], [0.25, 2.0]])
    raster = rasterize_boundary(nodes, values, (10, 12))
    assert raster.shape == (10, 12, 2)
    assert raster[5, 3].tolist() == [1.5, -0.5]
    assert raster[2, 7].tolist() == [0.25, 2.0]
    assert np.count_nonzero(raster.any(axis=-1)) == 2


@pytest.mark.needs_data
def test_boundary_displacement_on_real_masks():
    from cellreg import sequences

    masks = sequences.load_masks("Series015")
    nodes, values = boundary_displacement(masks[1], masks[0], 100)
    assert nodes.shape == (100, 2)
    # Consecutive frames move by a few pixels, not by tens.
    assert 0.1 < np.linalg.norm(values, axis=1).mean() < 10.0


def test_elastic_extension_keeps_the_interior_and_is_continuous(disk_mask, ellipse_mask):
    from scipy import ndimage

    base = FEMConfig(n_points=40)
    ext = FEMConfig(n_points=40, extension="elastic", frame_mesh_size=10.0)
    plain = solve_pair(ellipse_mask, disk_mask, base)
    field = solve_pair(ellipse_mask, disk_mask, ext)

    # Dirichlet datum on the contour decouples the two problems.
    deep = ndimage.binary_erosion(ellipse_mask, iterations=2)
    assert np.abs(field[deep] - plain[deep]).max() < 1e-2 * np.abs(plain).max()

    # Zero on the frame edge ...
    for edge in (field[0], field[-1], field[:, 0], field[:, -1]):
        assert np.abs(edge).max() < 1e-6
    # ... and no jump across the contour: a pixel just outside is close to its nearest
    # contour pixel, whereas the published target drops to ~0 there.
    ring = ellipse_mask & ~ndimage.binary_erosion(ellipse_mask)
    outer = ndimage.binary_dilation(ellipse_mask) & ~ellipse_mask
    _, (iy, ix) = ndimage.distance_transform_edt(~ring, return_indices=True)
    jump = np.linalg.norm(field - field[iy, ix], axis=-1)[outer].mean()
    scale = np.linalg.norm(field[ring], axis=-1).mean()
    assert jump < 0.3 * scale


@pytest.mark.needs_data
def test_stored_masks_are_true_on_the_background():
    """The FEM field lives on ~mask; robustness regions must be built from that."""
    from cellreg import sequences

    masks = sequences.load_masks("Series015")
    field = solve_pair(masks[5], masks[4], FEMConfig())
    on = np.linalg.norm(field, axis=-1) > 0
    assert (on & ~masks[5]).sum() > 10 * (on & masks[5]).sum()


def test_filtered_fem_baselines_reduce_to_fem_at_infinity(disk_mask, ellipse_mask):
    from cellreg.fem.operator import smooth_boundary, truncate_modes
    from cellreg.operators import resolve_operator

    rng = np.random.default_rng(0)
    values = rng.normal(size=(100, 2))
    assert smooth_boundary(values, None) is values
    np.testing.assert_allclose(smooth_boundary(values, 50), values, atol=1e-12)
    smooth = smooth_boundary(values, 4)
    assert np.abs(np.fft.rfft(smooth, axis=0)[5:]).max() < 1e-9
    np.testing.assert_allclose(smooth.mean(axis=0), values.mean(axis=0), atol=1e-12)

    # Mode layout of neuralop 0.2.0 SpectralConv2d: [:K/2] and [-K/2:] rows, [:K/2] cols.
    field = rng.normal(size=(40, 30, 2)).astype(np.float32)
    spec = np.fft.rfft2(truncate_modes(field, 8), axes=(0, 1))
    kept = np.abs(spec).max(axis=-1) > 1e-4
    assert kept[:4, :4].all() and kept[-4:, :4].all()
    # irfft2 makes the kept column 0 Hermitian, which can also light up row K/2 there.
    kept[:5, :4] = kept[-4:, :4] = False
    assert not kept.any()
    assert truncate_modes(field, None) is field

    masks = np.stack([ellipse_mask, disk_mask])
    fem = resolve_operator("fem").fields("", masks=masks)
    for spec_ in ("fem_trunc:inf", "fem_smooth:inf"):
        np.testing.assert_array_equal(resolve_operator(spec_).fields("", masks=masks), fem)
    assert not np.allclose(resolve_operator("fem_smooth:2").fields("", masks=masks), fem)
