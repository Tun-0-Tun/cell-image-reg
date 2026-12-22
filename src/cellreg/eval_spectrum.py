"""What a learned operator does to its teacher's field near the contour, harmonic by harmonic.

If training fits the smooth part of the boundary behaviour before (and better
than) the rough part, the network's field next to the contour is a low-passed
copy of FEM's, which would explain both its edge over FEM on the boundary
landmarks and its weaker response to contour perturbations.  This module
measures that directly: both fields are read along a closed curve just inside
the nucleus, Fourier-transformed along it (as
:func:`cellreg.fem.operator.smooth_boundary` does with the datum), and compared.

Why inside and not on the contour itself: the stored FEM targets jump to zero
at the contour (``extension="none"``), and on the contour pixels the datum is
rasterised to, about half of the targets are exactly zero.  A network trained
on them learns that jump, so reading either field there measures the jump.
From two pixels in, every target is the elastic solution.  The curve is the
contour of the domain mask eroded by ``depth`` pixels, sampled at ``n_points``.

Per operator it reports

* ``transfer``  ``H(m) = <Re P_m conj F_m> / <|F_m|^2>``, the gain applied to
  harmonic ``m`` relative to FEM (1 = passed unchanged);
* ``hi_frac``   share of the shape energy (harmonics >= 1; harmonic 0 is the
  translation) above harmonic ``cut``, for the operator and for FEM;
* ``err_lo`` / ``err_hi``  RMS displacement error against FEM along the curve,
  in px, carried by harmonics ``0..cut`` and above; by Parseval
  ``err_lo**2 + err_hi**2`` is the mean squared error.

FEM-S(M) and FEM-T(K) are accepted too and give the reference lines.
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pandas as pd

from . import sequences
from .contours.extract import contour_image, contour_points
from .data.pairs import PairStore
from .data.splits import Split
from .fem.operator import FEMConfig, solve_pair, truncate_modes
from .operators import Operator

__all__ = ["boundary_spectrum", "band_summary", "inner_curve"]


def inner_curve(mask: np.ndarray, depth: int, n_points: int) -> np.ndarray:
    """``(n_points, 2)`` integer ``(x, y)`` on the contour ``depth`` px inside the nucleus.

    ``mask`` is a stored mask, True on the background.
    """
    from scipy import ndimage

    nucleus = ndimage.binary_erosion(~mask, iterations=depth) if depth else ~mask
    return contour_points(contour_image(~nucleus), n_points).astype(int)


def _weights(n_points: int) -> np.ndarray:
    """Parseval weights of an rfft: interior harmonics stand for two."""
    weights = np.full(n_points // 2 + 1, 2.0)
    weights[0] = 1.0
    if n_points % 2 == 0:
        weights[-1] = 1.0
    return weights / n_points**2


def _field_fn(operator: Operator, stores, split: Split, part: str, device: str):
    """``(source, k) -> (H, W, 2)`` field of the operator for pair ``k``."""
    if operator.kind == "fem":
        cfg = dataclasses.replace(FEMConfig(), boundary_harmonics=operator.harmonics)
        load_masks = functools.lru_cache(sequences.load_masks)

        def field(source: str, k: int) -> np.ndarray:
            store = stores[source]
            if operator.harmonics is None:
                out = np.asarray(store.targets[k])
            else:
                i, j = store.index[k]
                masks = load_masks(source)
                out = solve_pair(masks[j], masks[i], cfg)
            return out if operator.modes is None else truncate_modes(out, operator.modes)

        return field

    import torch

    from .data.torch_dataset import PairDataset
    from .models import get_spec, load_checkpoint

    if operator.canonical_grid:
        raise ValueError("boundary-spectrum reads frame fields; canonical-grid models are not supported")
    spec = get_spec(operator.model)
    model = load_checkpoint(operator.model, operator.checkpoint, device).eval()
    dataset = PairDataset(stores, split, part, with_intensity_channel=spec.extra_channel == "intensity",
                          with_sdf=spec.extra_channel == "sdf",
                          raster_bounds=operator.raster_bounds)
    position = {item: n for n, item in enumerate(dataset.items)}

    def field(source: str, k: int) -> np.ndarray:
        with torch.no_grad():
            inputs = dataset[position[(source, k)]]["input"][None].to(device)
            return model(inputs)[0].permute(1, 2, 0).cpu().numpy()

    return field


def boundary_spectrum(
    operator: Operator,
    stores: dict[str, PairStore],
    split: Split,
    part: str = "test",
    device: str = "cpu",
    cut: int = 8,
    depth: int = 3,
    n_points: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-harmonic averages and per-pair band summaries for one operator."""
    field = _field_fn(operator, stores, split, part, device)
    weights = _weights(n_points)[:, None]
    lo, hi = slice(0, cut + 1), slice(cut + 1, None)

    rows, sums = [], None
    for source, indices in split.parts[part].items():
        store = stores[source]
        masks = sequences.load_masks(source)
        for k in map(int, indices):
            x, y = inner_curve(masks[store.index[k][1]], depth, n_points).T
            p = np.fft.rfft(field(source, k)[y, x].astype(float), axis=0)  # (harmonics, 2)
            f = np.fft.rfft(np.asarray(store.targets[k])[y, x].astype(float), axis=0)
            pred_power = (weights * np.abs(p) ** 2).sum(axis=1)
            fem_power = (weights * np.abs(f) ** 2).sum(axis=1)
            cross = (weights * (p * f.conj()).real).sum(axis=1)
            err_power = (weights * np.abs(p - f) ** 2).sum(axis=1)
            stack = np.stack([pred_power, fem_power, cross, err_power])
            sums = stack if sums is None else sums + stack
            rows.append({
                "operator": operator.name, "label": operator.label, "source": source, "pair": k,
                "hi_frac_pred": pred_power[hi].sum() / pred_power[1:].sum(),
                "hi_frac_fem": fem_power[hi].sum() / fem_power[1:].sum(),
                "err_lo": float(np.sqrt(err_power[lo].sum())),
                "err_hi": float(np.sqrt(err_power[hi].sum())),
            })

    pred_power, fem_power, cross, err_power = sums / len(rows)
    spectrum = pd.DataFrame({
        "operator": operator.name, "label": operator.label, "m": np.arange(len(fem_power)),
        "pred_power": pred_power, "fem_power": fem_power, "cross": cross,
        "err_power": err_power, "transfer": cross / fem_power, "n_pairs": len(rows),
    })
    return spectrum, pd.DataFrame(rows)


def band_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per operator: mean shares, RMS band errors over the pairs."""
    grouped = pairs.groupby(["operator", "label"], sort=False)
    return pd.DataFrame({
        "hi_frac_pred": grouped.hi_frac_pred.mean(),
        "hi_frac_fem": grouped.hi_frac_fem.mean(),
        "err_lo": grouped.err_lo.apply(lambda v: np.sqrt((v**2).mean())),
        "err_hi": grouped.err_hi.apply(lambda v: np.sqrt((v**2).mean())),
        "n_pairs": grouped.size(),
    }).reset_index()
