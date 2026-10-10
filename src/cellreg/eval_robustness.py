"""Sensitivity of the operators to perturbations of the segmentation mask.

For each perturbation family and each operator ``A``, the field ``A(u0 + d)``
computed on the perturbed masks is compared with ``A(u0)`` computed on the
clean masks of the same sequence.  Each operator is therefore compared against
itself, and the FEM reference is recomputed on the perturbed masks rather than
reused, so both operators see the same perturbation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import sequences
from .contours.extract import contour_image, contour_points
from .fem.operator import FEMConfig
from .metrics.fields import field_metrics
from .operators import Operator
from .perturb import (
    PERTURBATION_ORDER,
    PERTURBATIONS,
    PerturbationSpec,
    alpha_for_k,
    boundary_datum_shift,
    contour_mismatch,
    perturbed_masks,
)
from .runs import Run

__all__ = [
    "perturb_sequence",
    "severity_table",
    "robustness_table",
    "operator_difference",
    "depth_profile",
]


def perturb_sequence(masks: np.ndarray, spec: PerturbationSpec) -> np.ndarray:
    """Apply one perturbation to every frame of a mask stack."""
    return np.stack([spec.apply(frame) for frame in masks])


# --------------------------------------------------------------------------
# severity: c, c', alpha
# --------------------------------------------------------------------------
def severity_table(
    sources: list[str] | None = None,
    perturbations: list[str] | None = None,
    k_values: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
    n_points: int = 100,
    prefer: str = "stored",
    matching: str = "index",
    delta_pairs: int | None = 8,
    progress: bool = True,
) -> pd.DataFrame:
    """Positional and tangent mismatch of every perturbation, and ``alpha(k)``.

    One row per (sequence, perturbation): ``c`` and ``c'`` averaged over frames,
    and ``alpha = (k - c) / c'`` for each requested ``k``.

    Also reports ``delta``, the RMS change of the Dirichlet datum itself, over
    the first ``delta_pairs`` consecutive frame pairs (``None`` for all, ``0``
    to skip).  This is the magnitude the operators actually see, and it does not
    track ``c``: see :func:`cellreg.perturb.boundary_datum_shift`.
    """
    seqs = sequences.resolve(sources)
    names = perturbations or PERTURBATION_ORDER
    records = []

    for seq in seqs:
        masks = sequences.load_masks(seq.source)
        clean = [contour_points(contour_image(m), n_points) for m in masks]

        for name in names:
            spec = PERTURBATIONS[name]
            stack, origin = perturbed_masks(seq.source, name, masks, prefer=prefer)
            if progress:
                print(f"  {seq.sid} {spec.label:6s} ({name}, {origin})", flush=True)
            cs, cps = [], []
            for perturbed_frame, clean_contour in zip(stack, clean, strict=True):
                try:
                    perturbed = contour_points(contour_image(perturbed_frame), n_points)
                except ValueError:
                    continue  # perturbation destroyed the contour on this frame
                c, c_prime = contour_mismatch(clean_contour, perturbed, matching=matching)
                cs.append(c)
                cps.append(c_prime)

            if not cs:
                continue
            row = {
                "sid": seq.sid,
                "source": seq.source,
                "perturbation": name,
                "label": spec.label,
                "family": spec.family,
                "masks": origin,
                "matching": matching,
                "frames": len(cs),
                "c": float(np.mean(cs)),
                "c_prime": float(np.mean(cps)),
                "delta": (
                    boundary_datum_shift(masks, stack, n_points, delta_pairs)
                    if delta_pairs != 0
                    else float("nan")
                ),
            }
            for k in k_values:
                row[f"alpha_k{k:g}"] = float(
                    np.mean([alpha_for_k(c, cp, k) for c, cp in zip(cs, cps, strict=True)])
                )
            records.append(row)

    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------
# response of the operators
# --------------------------------------------------------------------------
def robustness_table(
    operators: list[Operator],
    sources: list[str] | None = None,
    perturbations: list[str] | None = None,
    cfg: FEMConfig | None = None,
    device: str = "cpu",
    region: str = "frame",
    prefer: str = "stored",
    run: Run | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Deviation of each operator's field under each perturbation.

    Columns: ``operator, label, sid, source, perturbation, mse, epe, jde``.

    ``region`` chooses where the averages are taken, and the choice decides the
    answer:

    ``"frame"``
        The whole image, which is what the published numbers do.  The FEM field
        is identically zero outside the nucleus while a spectral operator is
        not, and a perturbation moves the domain boundary itself, so most of
        the average comes from the annulus between the clean and perturbed
        boundaries.  That measures *that the mask moved*, not how the interior
        solution responded.

    ``"clean_mask"``
        Inside the clean nucleus.  Well posed only where the perturbation
        expands the mask; under erosion the perturbed FEM field is zero on a
        ring inside the clean mask, which inflates the FEM response.

    ``"intersection"``
        Inside both the clean and the perturbed nucleus.  Both fields solve the
        same problem there, so this is the region where the comparison means
        what it claims to mean.  Recommended.
    """
    seqs = sequences.resolve(sources)
    names = perturbations or PERTURBATION_ORDER
    records = []

    for seq in seqs:
        clean_masks = sequences.load_masks(seq.source)

        baseline: dict[str, np.ndarray] = {}
        for operator in operators:
            if progress:
                print(f"  {seq.sid} clean   {operator.name}", flush=True)
            baseline[operator.name] = operator.fields(
                seq.source, masks=clean_masks, cfg=cfg, device=device
            )

        for name in names:
            spec = PERTURBATIONS[name]
            stack, origin = perturbed_masks(seq.source, name, clean_masks, prefer=prefer)
            # The field at index t is posed on the nucleus of frame t+1.
            if region == "frame":
                where = None
            elif region == "clean_mask":
                where = ~clean_masks[1:]
            elif region == "intersection":
                where = ~clean_masks[1:] & ~stack[1:]
            else:
                raise ValueError(f"unknown region {region!r}")

            for operator in operators:
                if progress:
                    print(f"  {seq.sid} {spec.label:6s} {operator.name} ({origin})", flush=True)
                try:
                    fields = operator.fields(seq.source, masks=stack, cfg=cfg, device=device)
                except Exception as error:  # a perturbation can break contour tracing
                    print(f"    skipped: {type(error).__name__}: {error}")
                    continue
                metrics = field_metrics(fields, baseline[operator.name], mask=where)
                records.append(
                    {
                        "operator": operator.name,
                        "label": operator.label,
                        "sid": seq.sid,
                        "source": seq.source,
                        "perturbation": name,
                        "perturbation_label": spec.label,
                        "family": spec.family,
                        "masks": origin,
                        "region": region,
                        **metrics,
                    }
                )

    table = pd.DataFrame.from_records(records)
    if run is not None and not table.empty:
        run.save_table("robustness_raw", table)
    return table


def operator_difference(
    table: pd.DataFrame, reference: str = "fem", other: str = "uno"
) -> pd.DataFrame:
    """``reference - other`` per perturbation, with the spread across sequences.

    Positive values mean the second operator responds *less* strongly to the
    perturbation, which is the sign convention of the paper's figures.
    """
    metrics = ["mse", "epe", "jde"]
    pivot = table.pivot_table(
        index=["perturbation", "perturbation_label", "family", "sid"],
        columns="operator",
        values=metrics,
    )
    missing = [op for op in (reference, other) if op not in table["operator"].unique()]
    if missing:
        raise KeyError(f"operators missing from the table: {missing}")

    difference = pd.DataFrame(
        {metric: pivot[(metric, reference)] - pivot[(metric, other)] for metric in metrics}
    ).reset_index()

    aggregated = difference.groupby(
        ["perturbation", "perturbation_label", "family"], as_index=False
    ).agg({m: ["mean", "std"] for m in metrics})
    aggregated.columns = [
        c[0] if not c[1] else f"{c[0]}_{c[1]}" for c in aggregated.columns.to_flat_index()
    ]
    aggregated["reference"] = reference
    aggregated["other"] = other

    order = {name: i for i, name in enumerate(PERTURBATION_ORDER)}
    return aggregated.sort_values("perturbation", key=lambda s: s.map(order)).reset_index(drop=True)


# --------------------------------------------------------------------------
# where in the nucleus the perturbation lands
# --------------------------------------------------------------------------
DEPTH_BINS = ((0, 3), (3, 6), (6, 12), (12, 24), (24, 48), (48, 10_000))


# NOTE on polarity: the stored masks (and their perturbed versions) are True on
# the BACKGROUND and False on the nucleus; contour_image inverts them.  Every
# "inside the nucleus" region below is therefore ``~mask``.  Before this was
# fixed, "clean_mask"/"intersection" and the depth profile were computed over
# the background, where the FEM field is zero by construction.
def depth_profile(
    operators: list[Operator],
    sources: list[str] | None = None,
    perturbations: list[str] | None = None,
    cfg: FEMConfig | None = None,
    device: str = "cpu",
    prefer: str = "stored",
    bins: tuple[tuple[int, int], ...] = DEPTH_BINS,
    progress: bool = True,
) -> pd.DataFrame:
    """How far into the nucleus a perturbation of the contour propagates.

    This separates the two candidate explanations of the robustness result.
    A solution of an elliptic Dirichlet problem attenuates boundary data with
    depth, so FEM's response must be a boundary layer that decays to nothing.
    A response that were instead an artefact of rebuilding the mesh would be
    spatially unstructured and present at every depth.

    The learned operators mix information through global Fourier modes of the
    whole frame and have no mechanism for depth-dependent attenuation, so the
    comparison is a direct test of whether they inherit that property.

    Returns one row per (operator, sequence, perturbation, depth bin) with the
    mean end-point deviation there, measured inside the intersection of the
    clean and perturbed nucleus.
    """
    from scipy import ndimage

    cfg = cfg or FEMConfig()
    seqs = sequences.resolve(sources)
    names = perturbations or PERTURBATION_ORDER
    records = []

    for seq in seqs:
        clean_masks = sequences.load_masks(seq.source)
        baseline = {
            op.name: op.fields(seq.source, masks=clean_masks, cfg=cfg, device=device)
            for op in operators
        }

        for name in names:
            spec = PERTURBATIONS[name]
            stack, _ = perturbed_masks(seq.source, name, clean_masks, prefer=prefer)
            interior = ~clean_masks[1:] & ~stack[1:]
            depth = np.stack([ndimage.distance_transform_edt(f) for f in interior])

            for operator in operators:
                if progress:
                    print(f"  {seq.sid} {spec.label:6s} {operator.name}", flush=True)
                fields = operator.fields(seq.source, masks=stack, cfg=cfg, device=device)
                deviation = np.linalg.norm(fields - baseline[operator.name], axis=-1)

                for low, high in bins:
                    where = interior & (depth >= low) & (depth < high)
                    if where.sum() < 50:
                        continue
                    records.append(
                        {
                            "operator": operator.name,
                            "label": operator.label,
                            "sid": seq.sid,
                            "perturbation": name,
                            "perturbation_label": spec.label,
                            "depth_min": low,
                            "depth_max": high,
                            "pixels": int(where.sum()),
                            "deviation": float(deviation[where].mean()),
                        }
                    )

    return pd.DataFrame.from_records(records)
