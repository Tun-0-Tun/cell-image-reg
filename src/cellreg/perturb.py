"""Synthetic perturbations of segmentation masks, and their severity.

Three families stand in for segmentation error.  All three are implemented the
same way and differ only in how the offset varies along the boundary:

    normal offset   constant offset          (morphological dilation/erosion)
    trigonometric   sinusoidal modulation    (smooth, periodic waviness)
    nonlinear       smooth random field      (organic, non-repeating)

For the last two the offset is applied by thresholding the signed distance
transform, ``sdt >= -delta``, which moves the boundary by ``delta`` along its
normal.  Note what that means: *every* family is a normal displacement, and
they differ in the spatial spectrum of its amplitude, not in its direction.
The paper describes the trigonometric and nonlinear families as coordinate
warps ``x -> x + u(x)`` with ``u`` sinusoidal or polynomial, which is not what
the code does; see docs/paper-todo-answers.md.

The severity of a perturbation is summarised by ``k = c + alpha c'``, where
``c`` is the mean positional mismatch between original and perturbed contour
samples and ``c'`` the mean mismatch of their tangents.  A family has fixed
``c`` and ``c'``, so prescribing ``k`` fixes ``alpha = (k - c) / c'``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "PerturbationSpec",
    "PERTURBATIONS",
    "apply_perturbation",
    "normal_offset",
    "trigonometric",
    "nonlinear",
    "contour_mismatch",
    "contour_tangent",
    "alpha_for_k",
    "boundary_datum_shift",
    "stored_masks",
    "perturbed_masks",
]


# --------------------------------------------------------------------------
# families
# --------------------------------------------------------------------------
def _as_bool(mask: np.ndarray) -> np.ndarray:
    return np.asarray(mask) > 0


def _signed_distance(mask: np.ndarray) -> np.ndarray:
    """Positive inside the mask, negative outside."""
    from scipy.ndimage import distance_transform_edt

    inside = _as_bool(mask)
    return distance_transform_edt(inside) - distance_transform_edt(~inside)


def _post_smooth(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    from skimage.morphology import closing, disk, opening

    element = disk(int(radius))
    return closing(opening(mask, footprint=element), footprint=element)


def normal_offset(mask: np.ndarray, pixels: int, shape: str = "disk") -> np.ndarray:
    """Dilate (``pixels > 0``) or erode (``pixels < 0``) by a fixed radius."""
    from skimage.morphology import dilation, disk, erosion, square

    binary = _as_bool(mask)
    radius = abs(int(pixels))
    if radius < 1:
        return binary.copy()
    # Both footprints are symmetric and odd-sized, so `dilation`/`erosion`
    # agree with the deprecated `binary_*` functions they replace.
    element = disk(radius) if shape == "disk" else square(2 * radius + 1)
    op = dilation if pixels > 0 else erosion
    return op(binary, footprint=element)


def trigonometric(
    mask: np.ndarray,
    max_deviation: float = 3.0,
    direction: str = "out",
    wavelength_px: float = 57.0,
    orientation_deg: float | None = None,
    phase: float | None = None,
    harmonics: int = 2,
    noise_weight: float = 0.15,
    noise_sigma: float | None = None,
    post_smooth_px: int = 0,
    random_state: int | None = None,
) -> np.ndarray:
    """Sinusoidal boundary waviness along a random orientation."""
    from scipy.ndimage import gaussian_filter

    if direction not in ("out", "in"):
        raise ValueError("direction must be 'out' or 'in'")
    if wavelength_px <= 0:
        raise ValueError("wavelength_px must be > 0")
    if max_deviation == 0:
        return _as_bool(mask).copy()

    rng = np.random.default_rng(random_state)
    height, width = np.asarray(mask).shape
    yy, xx = np.mgrid[0:height, 0:width]

    if orientation_deg is None:
        orientation_deg = float(rng.uniform(0, 180))
    if phase is None:
        phase = float(rng.uniform(0, 2 * np.pi))

    theta = np.deg2rad(orientation_deg)
    t = xx * np.cos(theta) + yy * np.sin(theta)
    base = np.sin(2 * np.pi * t / wavelength_px + phase)

    if harmonics > 1:
        for k in range(2, harmonics + 1):
            base += (1.0 / k**2) * np.sin(2 * np.pi * k * t / wavelength_px + phase * (k + 0.3))
        base /= np.max(np.abs(base)) + 1e-8

    if noise_weight > 0:
        sigma = noise_sigma if noise_sigma is not None else max(1.5, wavelength_px / 6.0)
        noise = gaussian_filter(rng.standard_normal((height, width)).astype(np.float32), sigma=sigma)
        noise /= np.max(np.abs(noise)) + 1e-8
        base = np.clip(base + noise_weight * noise, -1.0, 1.0)

    amplitude = 0.5 * (base + 1.0)  # to [0, 1]: one global direction
    delta = amplitude * max_deviation * (1.0 if direction == "out" else -1.0)
    return _post_smooth(_signed_distance(mask) >= -delta, post_smooth_px)


def nonlinear(
    mask: np.ndarray,
    max_deviation: float = 3.0,
    direction: str = "out",
    slope_degree: float = 1.0,
    smooth_sigma: float | None = None,
    wavelength_px: float | None = None,
    post_smooth_px: int = 0,
    random_state: int | None = None,
) -> np.ndarray:
    """Smooth random boundary displacement with a prescribed correlation length."""
    from scipy.ndimage import gaussian_filter

    if direction not in ("out", "in"):
        raise ValueError("direction must be 'out' or 'in'")
    if slope_degree < 0:
        raise ValueError("slope_degree must be >= 0")
    if max_deviation == 0:
        return _as_bool(mask).copy()

    rng = np.random.default_rng(random_state)
    height, width = np.asarray(mask).shape

    if wavelength_px is not None and wavelength_px > 0:
        smooth_sigma = wavelength_px / 3.0
    if smooth_sigma is None:
        smooth_sigma = max(2.0, min(height, width) * 0.05)

    field_ = gaussian_filter(
        rng.standard_normal((height, width)).astype(np.float32), sigma=smooth_sigma, mode="reflect"
    )
    field_ /= np.max(np.abs(field_)) + 1e-8

    amplitude = np.abs(field_) ** slope_degree if slope_degree != 1.0 else np.abs(field_)
    delta = amplitude * max_deviation * (1.0 if direction == "out" else -1.0)
    return _post_smooth(_signed_distance(mask) >= -delta, post_smooth_px)


# --------------------------------------------------------------------------
# the catalogue used in the paper
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PerturbationSpec:
    """One row of the paper's perturbation-parameter table."""

    name: str  # internal id, as in the old file names
    label: str  # paper label: N+-d, T1..T4, NL1..NL3
    family: str  # "normal" | "trigonometric" | "nonlinear"
    params: dict[str, Any] = field(default_factory=dict)

    def apply(self, mask: np.ndarray) -> np.ndarray:
        return apply_perturbation(mask, self)


def apply_perturbation(mask: np.ndarray, spec: PerturbationSpec) -> np.ndarray:
    fn = {"normal": normal_offset, "trigonometric": trigonometric, "nonlinear": nonlinear}[
        spec.family
    ]
    return fn(mask, **spec.params)


def _normal(pixels: int) -> PerturbationSpec:
    sign = "+" if pixels > 0 else "-"
    return PerturbationSpec(
        name=f"linear_diff_{pixels}",
        label=f"N{sign}{abs(pixels)}",
        family="normal",
        params=dict(pixels=pixels, shape="disk"),
    )


#: The eleven perturbations of the study.  ``name`` is the identifier used in
#: the legacy file names and CSVs, ``label`` the one used in the paper.
PERTURBATIONS: dict[str, PerturbationSpec] = {
    p.name: p
    for p in [
        *[_normal(d) for d in (-3, -2, -1, 1, 2, 3)],
        PerturbationSpec(
            "trig_1",
            "T1",
            "trigonometric",
            dict(max_deviation=3, wavelength_px=57, harmonics=2, noise_weight=0.15, random_state=123),
        ),
        PerturbationSpec(
            "trig_2",
            "T2",
            "trigonometric",
            dict(max_deviation=3, wavelength_px=60, harmonics=1, noise_weight=0.15, random_state=456),
        ),
        PerturbationSpec(
            "trig3",
            "T3",
            "trigonometric",
            dict(max_deviation=6, wavelength_px=64, harmonics=2, noise_weight=0.2, random_state=789),
        ),
        PerturbationSpec(
            "trig4",
            "T4",
            "trigonometric",
            dict(max_deviation=6, wavelength_px=64, harmonics=2, noise_weight=0.2, random_state=1011),
        ),
        PerturbationSpec(
            "nonlinear1",
            "NL1",
            "nonlinear",
            dict(max_deviation=3, wavelength_px=50, post_smooth_px=1, random_state=1),
        ),
        PerturbationSpec(
            "nonlinear2",
            "NL2",
            "nonlinear",
            dict(max_deviation=4, wavelength_px=60, post_smooth_px=1, random_state=2),
        ),
        PerturbationSpec(
            "nonlinear3",
            "NL3",
            "nonlinear",
            dict(max_deviation=5, wavelength_px=70, post_smooth_px=1, random_state=3),
        ),
    ]
}

#: Plot order: normal offsets, then trigonometric, then nonlinear.
PERTURBATION_ORDER = [
    "linear_diff_-3",
    "linear_diff_-2",
    "linear_diff_-1",
    "linear_diff_1",
    "linear_diff_2",
    "linear_diff_3",
    "trig_1",
    "trig_2",
    "trig3",
    "trig4",
    "nonlinear1",
    "nonlinear2",
    "nonlinear3",
]


def label_of(name: str) -> str:
    spec = PERTURBATIONS.get(name)
    return spec.label if spec else name


# --------------------------------------------------------------------------
# stored versus regenerated masks
# --------------------------------------------------------------------------
def stored_masks(source: str, name: str) -> np.ndarray | None:
    """The perturbed stack used for the published figures, if it was imported.

    The generators are stochastic and the original seeds were not recorded, so
    regenerating a family reproduces its *statistics* but not the exact masks.
    Where the original stacks exist under ``data/raw/perturbed`` they are the
    authoritative input and are preferred.  Returns ``None`` if absent.
    """
    from . import paths

    path = paths.RAW / "perturbed" / source / f"{name}.tif"
    if not path.exists():
        return None

    import imageio.v2 as imageio

    return np.asarray(imageio.imread(str(path))) > 0


def perturbed_masks(
    source: str, name: str, clean: np.ndarray, prefer: str = "stored"
) -> tuple[np.ndarray, str]:
    """Perturbed stack for one (sequence, perturbation), and where it came from.

    ``prefer`` is ``"stored"``, ``"generated"`` or ``"stored_only"``.
    """
    if prefer in ("stored", "stored_only"):
        stack = stored_masks(source, name)
        if stack is not None:
            if stack.shape != clean.shape:
                raise ValueError(
                    f"stored perturbation {name} for {source} has shape {stack.shape}, "
                    f"but the clean stack is {clean.shape}"
                )
            return stack, "stored"
        if prefer == "stored_only":
            raise FileNotFoundError(f"no stored masks for {source}/{name}")

    return np.stack([PERTURBATIONS[name].apply(frame) for frame in clean]), "generated"


# --------------------------------------------------------------------------
# severity
# --------------------------------------------------------------------------
def arc_step(points: np.ndarray) -> float:
    """Mean spacing between consecutive samples of a closed contour."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return float(steps.mean()) if len(steps) else 1.0


def contour_tangent(points: np.ndarray) -> np.ndarray:
    """Central-difference tangent, ``(c_{i+1} - c_{i-1}) / (2h)``.

    ``h`` is the contour's own mean arc-length step, so the tangent is a unit
    vector for a smoothly sampled contour rather than a step of ``h`` pixels.
    Dividing by ``h`` matters: it is what puts ``c'`` on a scale comparable to
    ``c`` in the severity ``k = c + alpha c'``.
    """
    h = arc_step(points)
    if h < 1e-10:
        return np.zeros_like(points)
    return (np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)) / (2.0 * h)


def contour_mismatch(
    contour_a: np.ndarray, contour_b: np.ndarray, matching: str = "index"
) -> tuple[float, float]:
    """Positional and tangent mismatch ``(c, c')`` between two contours.

    Both are means over samples of the Euclidean norm of a difference: of the
    positions for ``c``, of the tangents for ``c'``.

    ``matching`` selects which points are compared:

    ``"index"``
        Sample ``i`` of one contour against sample ``i`` of the other, which is
        the correspondence the paper's definition of ``c`` assumes and the same
        one the Dirichlet datum uses.

    ``"nearest"``
        Each sample against its nearest neighbour on the other contour, which
        is what the original script did.  It ignores tangential slip and so
        reports a mismatch roughly 10% smaller.
    """
    if contour_a.shape != contour_b.shape:
        raise ValueError("contours must have the same number of samples")

    if matching == "nearest":
        from .contours.extract import match_contours

        contour_b = match_contours(contour_a, contour_b)
    elif matching != "index":
        raise ValueError(f"matching must be 'index' or 'nearest', got {matching!r}")

    c = float(np.linalg.norm(contour_a - contour_b, axis=1).mean())
    c_prime = float(
        np.linalg.norm(contour_tangent(contour_a) - contour_tangent(contour_b), axis=1).mean()
    )
    return c, c_prime


def boundary_datum_shift(
    clean: np.ndarray, perturbed: np.ndarray, n_points: int = 100, max_pairs: int | None = None
) -> float:
    """RMS change of the Dirichlet datum itself, ``‖δ‖``.

    This is the quantity the sensitivity quotient divides by, and it is *not*
    the same as the positional contour mismatch ``c``.  Perturbing the mask
    moves the contour samples and also re-matches them against the target
    contour, so the prescribed displacement can change far more than the
    contour positions do.  Measured over consecutive frame pairs and averaged.

    Reporting it matters: two perturbation families can share ``c`` and differ
    threefold in ``‖δ‖``, in which case comparing operators "at fixed severity
    k" compares them at very different perturbation magnitudes.
    """
    from .contours.extract import boundary_displacement

    n_pairs = len(clean) - 1
    if max_pairs is not None:
        n_pairs = min(n_pairs, max_pairs)

    shifts = []
    for t in range(n_pairs):
        _, u_clean = boundary_displacement(clean[t + 1], clean[t], n_points)
        _, u_perturbed = boundary_displacement(perturbed[t + 1], perturbed[t], n_points)
        shifts.append(float(np.sqrt(np.mean(np.sum((u_perturbed - u_clean) ** 2, axis=1)))))
    return float(np.mean(shifts)) if shifts else float("nan")


def alpha_for_k(c: float, c_prime: float, k: float) -> float:
    """``alpha = (k - c) / c'``, the descriptor of a family at severity ``k``.

    Large ``alpha`` means the perturbation moves the contour without bending it
    (a near-pure normal offset); small or negative ``alpha`` means it distorts
    the tangents strongly relative to how far it moves the boundary.  ``alpha``
    goes negative whenever the prescribed ``k`` is below the family's own ``c``,
    which is a statement about the chosen ``k``, not about the perturbation.
    """
    if abs(c_prime) < 1e-10:
        return float("nan")
    return (k - c) / c_prime
