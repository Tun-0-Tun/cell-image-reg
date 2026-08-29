from __future__ import annotations

import numpy as np
import pytest

from cellreg.contours.chain_code import trace_boundary
from cellreg.contours.extract import (
    contour_image,
    contour_points,
    match_contours,
    resample_contour,
)
from cellreg.perturb import (
    PERTURBATION_ORDER,
    PERTURBATIONS,
    alpha_for_k,
    contour_mismatch,
    normal_offset,
)


def test_trace_boundary_walks_a_closed_loop(disk_mask):
    ring = contour_image(disk_mask)
    _, positions = trace_boundary(ring, 8, 0)
    assert len(positions) > 50
    # Consecutive traced pixels are 8-neighbours.
    steps = np.abs(np.diff(np.array(positions), axis=0)).max(axis=1)
    assert steps.max() <= 1


def test_trace_boundary_rejects_an_empty_image():
    with pytest.raises(ValueError, match="no foreground"):
        trace_boundary(np.zeros((5, 5), dtype=np.uint8))


def test_resample_is_uniform_in_arc_length():
    angles = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    circle = np.stack([10 * np.cos(angles), 10 * np.sin(angles)], axis=1)
    resampled = resample_contour(circle, 50)
    assert len(resampled) == 50
    steps = np.linalg.norm(np.diff(resampled, axis=0), axis=1)
    assert steps.std() / steps.mean() < 0.01


def test_contour_points_are_ordered_and_on_the_boundary(disk_mask):
    points = contour_points(contour_image(disk_mask), 60)
    assert points.shape == (60, 2)
    radius = np.linalg.norm(points - points.mean(axis=0), axis=1)
    assert radius.std() / radius.mean() < 0.05  # a disc stays a disc


def test_match_contours_picks_nearest_neighbours():
    source = np.array([[0.0, 0.0], [10.0, 0.0]])
    target = np.array([[0.2, 0.1], [9.7, -0.2], [50.0, 50.0]])
    matched = match_contours(source, target)
    assert matched.tolist() == [[0.2, 0.1], [9.7, -0.2]]


def test_normal_offset_grows_and_shrinks(disk_mask):
    grown = normal_offset(disk_mask, 3)
    shrunk = normal_offset(disk_mask, -3)
    assert shrunk.sum() < disk_mask.sum() < grown.sum()
    # A disc offset by d changes radius by about d.
    r0 = np.sqrt(disk_mask.sum() / np.pi)
    assert np.sqrt(grown.sum() / np.pi) - r0 == pytest.approx(3, abs=0.5)


def test_every_catalogued_perturbation_changes_the_mask(disk_mask):
    for name in PERTURBATION_ORDER:
        perturbed = PERTURBATIONS[name].apply(disk_mask)
        assert perturbed.shape == disk_mask.shape
        assert perturbed.sum() > 0
        changed = np.logical_xor(perturbed, disk_mask).sum()
        assert changed > 0, f"{name} left the mask unchanged"


def test_seeded_perturbations_are_reproducible(disk_mask):
    spec = PERTURBATIONS["trig_1"]
    assert np.array_equal(spec.apply(disk_mask), spec.apply(disk_mask))


def test_perturbation_catalogue_labels_are_unique():
    labels = [p.label for p in PERTURBATIONS.values()]
    assert len(labels) == len(set(labels))
    assert set(PERTURBATION_ORDER) == set(PERTURBATIONS)


def test_contour_mismatch_of_a_pure_translation():
    angles = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    circle = np.stack([20 * np.cos(angles), 20 * np.sin(angles)], axis=1)
    shifted = circle + np.array([2.0, 0.0])
    c, c_prime = contour_mismatch(circle, shifted)
    assert c == pytest.approx(2.0)
    # A translation does not change the tangents at all.
    assert c_prime == pytest.approx(0.0, abs=1e-9)


def test_alpha_is_large_when_tangents_barely_change():
    assert alpha_for_k(c=1.0, c_prime=0.01, k=3.0) == pytest.approx(200.0)
    # Below the family's own positional mismatch, alpha goes negative.
    assert alpha_for_k(c=4.0, c_prime=0.5, k=3.0) < 0
    assert np.isnan(alpha_for_k(c=1.0, c_prime=0.0, k=3.0))
