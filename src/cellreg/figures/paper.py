"""The figures of the manuscript, each rebuilt from a stored results table.

Every function takes data that a `cellreg` command has already written and
returns the paths it wrote.  Nothing here recomputes a field, so regenerating
the whole figure set is seconds, not hours, and a figure can never disagree
with the table it was drawn from.

The review notes on the current figures are addressed here: readable labels
instead of code identifiers, an explicit statement of what the error bars mean,
a zero line on every difference plot, a log axis where alpha spans decades, and
operators told apart by line style so the figures survive greyscale.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics.landmarks import POINT_KINDS
from ..perturb import PERTURBATION_ORDER
from .style import (
    CATEGORY_COLOR,
    CATEGORY_NAME,
    COLUMN_WIDTH_IN,
    FAMILY_COLOR,
    operator_kwargs,
    rc,
    save,
)

__all__ = [
    "fig_point_categories",
    "fig_error_curves",
    "fig_perturbation_response",
    "fig_alpha_response",
    "fig_alpha_vs_k",
    "fig_qualitative_perturbation",
    "fig_response_vs_delta",
]


# --------------------------------------------------------------------------
# Figure 1: what the landmarks are
# --------------------------------------------------------------------------
def fig_point_categories(
    source: str, out: Path, frame: int = 0, pixel_size_um: float | None = None
) -> list[Path]:
    """The three landmark categories on one frame."""
    from .. import sequences

    image = sequences.load_images(source)[frame]
    landmarks = {k: sequences.load_landmarks(source, k)[frame] for k in POINT_KINDS}

    with rc() as plt:
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN * 0.6, COLUMN_WIDTH_IN * 0.6))
        ax.imshow(image, cmap="gray", interpolation="nearest")
        ax.set_axis_off()
        ax.grid(False)

        for kind in POINT_KINDS:
            points = landmarks[kind]
            ax.scatter(
                points[:, 0],
                points[:, 1],
                s=6 if kind == "L" else 26,
                marker="." if kind == "L" else ("o" if kind == "I" else "s"),
                facecolors="none" if kind != "L" else CATEGORY_COLOR[kind],
                edgecolors=CATEGORY_COLOR[kind],
                linewidths=0.9,
                label=CATEGORY_NAME[kind],
            )

        if pixel_size_um:
            _scale_bar(ax, image.shape, pixel_size_um)
        ax.legend(loc="upper right", markerscale=1.2, labelspacing=0.3)
        return save(fig, out)


def _scale_bar(ax, shape: tuple[int, int], pixel_size_um: float, length_um: float = 5.0) -> None:
    height, width = shape
    length_px = length_um / pixel_size_um
    x0, y0 = 0.05 * width, 0.95 * height
    ax.plot([x0, x0 + length_px], [y0, y0], color="white", linewidth=2.5, solid_capstyle="butt")
    ax.text(
        x0 + length_px / 2,
        y0 - 0.02 * height,
        f"{length_um:g} um",
        color="white",
        ha="center",
        va="bottom",
        fontsize=8,
    )


# --------------------------------------------------------------------------
# Figure 2: frame-wise accuracy
# --------------------------------------------------------------------------
#: Two operators keep the panel readable; more than that and the line styles
#: stop being distinguishable.  The paper's figure compares these two.
DEFAULT_CURVE_OPERATORS = ("fem", "uno")


def fig_error_curves(
    curves: pd.DataFrame, out: Path, operators: list[str] | None = None, sids: list[str] | None = None
) -> list[Path]:
    """Per-frame landmark error, one panel per sequence.

    Colour is the point category, line style the operator: the six curves of a
    panel stay distinguishable in greyscale.  Without an explicit list, only
    the operators of :data:`DEFAULT_CURVE_OPERATORS` that are present are drawn.
    """
    available = list(curves["operator"].unique())
    if operators is None:
        # An operator is named `model@run_id`; match on the model part so the
        # default selection keeps working once runs are involved.
        operators = [
            o for o in available if o.split("@")[0] in DEFAULT_CURVE_OPERATORS
        ] or sorted(available)
    sids = sids or sorted(curves["sid"].unique())
    labels = curves.drop_duplicates("operator").set_index("operator")["label"].to_dict()

    with rc() as plt:
        n_rows = 1 + (len(operators) + len(POINT_KINDS) - 1) // 6
        fig, axes = plt.subplots(
            1,
            len(sids),
            figsize=(COLUMN_WIDTH_IN, 2.5 + 0.25 * n_rows),
            squeeze=False,
            layout="constrained",
        )
        for ax, sid in zip(axes[0], sids, strict=True):
            panel = curves[curves["sid"] == sid]
            for operator in operators:
                for kind in POINT_KINDS:
                    line = panel[(panel["operator"] == operator) & (panel["kind"] == kind)]
                    if line.empty:
                        continue
                    line = line.sort_values("frame")
                    ax.plot(
                        line["frame"],
                        line["error"],
                        **{**operator_kwargs(operator), "color": CATEGORY_COLOR[kind]},
                    )
            ax.set_title(f"Sequence {sid}")
            ax.set_xlabel("Frame index")
            ax.set_xlim(0, panel["frame"].max())
            ax.set_ylim(bottom=0)
        axes[0][0].set_ylabel("Mean registration error\nper point [px]")

        handles = [
            plt.Line2D([], [], color=CATEGORY_COLOR[k], linewidth=1.6, label=CATEGORY_NAME[k])
            for k in POINT_KINDS
        ] + [
            plt.Line2D([], [], color="black", label=labels.get(o, o), **_style_only(o))
            for o in operators
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=min(5, len(handles)),
        )
        return save(fig, out)


def _style_only(operator: str) -> dict:
    kwargs = operator_kwargs(operator)
    kwargs.pop("color", None)
    return kwargs


# --------------------------------------------------------------------------
# Figure 3: response per perturbation family
# --------------------------------------------------------------------------
_METRIC_AXIS = {
    "mse": "MSE difference [px$^2$]",
    "epe": "EPE difference [px]",
    "jde": "JDE difference [-]",
}


def fig_perturbation_response(
    difference: pd.DataFrame, out: Path, reference_label: str = "FEM", other_label: str = "U-NO"
) -> list[Path]:
    """Sensitivity difference per perturbation, for the three field metrics.

    Each bar is ``reference - other``, so a positive bar means the learned
    operator changes less under that perturbation.  Error bars are the standard
    deviation across the four sequences.
    """
    order = {name: i for i, name in enumerate(PERTURBATION_ORDER)}
    table = difference.sort_values("perturbation", key=lambda s: s.map(order))

    with rc() as plt:
        fig, axes = plt.subplots(1, 3, figsize=(COLUMN_WIDTH_IN, 2.9), layout="constrained")
        x = np.arange(len(table))
        colors = [FAMILY_COLOR.get(f, "#777777") for f in table["family"]]

        for ax, metric in zip(axes, ("mse", "epe", "jde"), strict=True):
            ax.bar(
                x,
                table[f"{metric}_mean"],
                yerr=table.get(f"{metric}_std"),
                color=colors,
                capsize=2,
                error_kw=dict(linewidth=0.8),
            )
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(
                table["perturbation_label"], rotation=90, fontsize=7, ha="center"
            )
            ax.set_ylabel(_METRIC_AXIS[metric])
            ax.grid(axis="x", visible=False)

        handles = [
            plt.Rectangle((0, 0), 1, 1, color=color, label=family.capitalize())
            for family, color in FAMILY_COLOR.items()
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=3)
        fig.suptitle(
            f"{reference_label} minus {other_label}: positive = {other_label} responds less",
            fontsize=9,
        )
        return save(fig, out)


# --------------------------------------------------------------------------
# Figure 4: response against the severity descriptor alpha
# --------------------------------------------------------------------------
def fig_alpha_response(
    difference: pd.DataFrame, severity: pd.DataFrame, out: Path, k: float = 3.0
) -> list[Path]:
    """The same three metrics against ``alpha`` at fixed severity ``k``.

    ``alpha`` spans three decades, so the axis is symmetric-log; families are
    identified by a colour legend rather than by overlapping point labels.
    """
    column = f"alpha_k{k:g}"
    alpha = severity.groupby(["perturbation", "label", "family"], as_index=False)[column].mean()
    merged = difference.merge(
        alpha, left_on=["perturbation", "perturbation_label", "family"],
        right_on=["perturbation", "label", "family"], how="inner",
    )

    with rc() as plt:
        fig, axes = plt.subplots(
            1, 3, figsize=(COLUMN_WIDTH_IN, 2.6), sharex=True, layout="constrained"
        )
        for ax, metric in zip(axes, ("mse", "epe", "jde"), strict=True):
            for family, group in merged.groupby("family"):
                ax.errorbar(
                    group[column],
                    group[f"{metric}_mean"],
                    yerr=group.get(f"{metric}_std"),
                    fmt="o",
                    markersize=4,
                    capsize=2,
                    linewidth=0.8,
                    color=FAMILY_COLOR.get(family, "#777777"),
                    label=family.capitalize(),
                )
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_xlabel(rf"$\alpha$ at $k={k:g}$")
            ax.set_ylabel(_METRIC_AXIS[metric])

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3)
        return save(fig, out)


def fig_alpha_vs_k(
    difference: pd.DataFrame, severity: pd.DataFrame, out: Path, k_values=(1.0, 2.0, 3.0, 4.0)
) -> list[Path]:
    """MSE difference against alpha at four severities, on a shared vertical axis.

    Supplementary: the ordering of the families does not change with ``k``,
    which is the only conclusion these panels support.
    """
    with rc() as plt:
        fig, axes = plt.subplots(
            1, len(k_values), figsize=(COLUMN_WIDTH_IN, 2.4), sharey=True, layout="constrained"
        )
        for ax, k in zip(axes, k_values, strict=True):
            column = f"alpha_k{k:g}"
            if column not in severity:
                continue
            alpha = severity.groupby(["perturbation", "label", "family"], as_index=False)[
                column
            ].mean()
            merged = difference.merge(
                alpha,
                left_on=["perturbation", "perturbation_label", "family"],
                right_on=["perturbation", "label", "family"],
                how="inner",
            )
            for family, group in merged.groupby("family"):
                ax.plot(
                    group[column],
                    group["mse_mean"],
                    "o",
                    markersize=4,
                    color=FAMILY_COLOR.get(family, "#777777"),
                    label=family.capitalize(),
                )
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_title(f"$k={k:g}$")
            ax.set_xlabel(r"$\alpha$")
        axes[0].set_ylabel(_METRIC_AXIS["mse"])

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3)
        return save(fig, out)


# --------------------------------------------------------------------------
# New figure: what a perturbation actually does
# --------------------------------------------------------------------------
def fig_qualitative_perturbation(
    source: str,
    perturbation: str,
    fields: dict[str, tuple[np.ndarray, np.ndarray]],
    out: Path,
    frame: int = 0,
) -> list[Path]:
    """Five panels: the masks, both operators' fields, and the deviation map.

    ``fields`` maps an operator label to ``(clean_field, perturbed_field)`` for
    the given frame.  Panels (c)-(e) share a colour scale.
    """
    from .. import sequences
    from ..contours.extract import contour_image, contour_points
    from ..perturb import PERTURBATIONS

    spec = PERTURBATIONS[perturbation]
    mask = sequences.load_masks(source)[frame + 1]
    perturbed = spec.apply(mask)
    contour_clean = contour_points(contour_image(mask), 0)
    contour_perturbed = contour_points(contour_image(perturbed), 0)

    labels = list(fields)
    magnitudes = [np.linalg.norm(v[1], axis=-1) for v in fields.values()]
    deviation = np.linalg.norm(fields[labels[-1]][1] - fields[labels[-1]][0], axis=-1)
    vmax = float(max(m.max() for m in magnitudes))

    with rc() as plt:
        fig, axes = plt.subplots(1, 5, figsize=(COLUMN_WIDTH_IN, 1.7))
        for ax in axes:
            ax.set_axis_off()
            ax.grid(False)

        axes[0].imshow(mask, cmap="gray")
        axes[0].plot(contour_clean[:, 0], contour_clean[:, 1], color="#0072B2", linewidth=0.8)
        axes[0].set_title("(a) mask", fontsize=8)

        axes[1].imshow(perturbed, cmap="gray")
        axes[1].plot(contour_clean[:, 0], contour_clean[:, 1], color="#0072B2", linewidth=0.8)
        axes[1].plot(
            contour_perturbed[:, 0], contour_perturbed[:, 1], color="#D55E00", linewidth=0.8
        )
        axes[1].set_title(f"(b) perturbed ({spec.label})", fontsize=8)

        for ax, label, magnitude, tag in zip(
            axes[2:4], labels, magnitudes, ("(c)", "(d)"), strict=False
        ):
            image = ax.imshow(magnitude, cmap="viridis", vmin=0, vmax=vmax)
            ax.set_title(f"{tag} {label}", fontsize=8)

        last = axes[4].imshow(deviation, cmap="magma", vmin=0, vmax=vmax)
        axes[4].set_title(f"(e) deviation, {labels[-1]}", fontsize=8)

        fig.colorbar(image, ax=axes[2:4], fraction=0.03, pad=0.02, label="|u| [px]")
        fig.colorbar(last, ax=axes[4], fraction=0.06, pad=0.04)
        return save(fig, out)


# --------------------------------------------------------------------------
# New figure: does the effect follow the amplitude or the spectrum?
# --------------------------------------------------------------------------
def fig_response_vs_delta(
    robustness: pd.DataFrame, severity: pd.DataFrame, out: Path, metric: str = "mse"
) -> list[Path]:
    """Each operator's response against the size of the perturbation it was given.

    ``‖δ‖`` is the RMS change of the Dirichlet datum, which is what the
    operators actually see; it does not track the contour mismatch ``c`` that
    the severity ``k`` is built from.

    A linear operator responds with ``MSE ∝ ‖δ‖²``, a slope of 2 on these axes,
    and the FEM reference must lie on it.  A learned operator that saturates
    outside its training distribution falls below that slope at large ‖δ‖.
    Reading where the operators separate answers whether the reduced
    sensitivity is about perturbation *amplitude* or about its *spectrum*.
    """
    delta = severity.groupby(["perturbation", "label", "family"], as_index=False)["delta"].mean()
    response = robustness.groupby(
        ["perturbation", "perturbation_label", "operator", "label"], as_index=False
    )[metric].mean()
    merged = response.merge(
        delta.rename(columns={"label": "perturbation_label"}),
        on=["perturbation", "perturbation_label"],
        how="inner",
    )

    with rc() as plt:
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN * 0.62, 3.0), layout="constrained")

        for operator, group in merged.groupby("operator"):
            group = group.sort_values("delta")
            # operator_kwargs also carries a marker and a line style; this plot
            # wants points only, so override both rather than passing twice.
            style = {**operator_kwargs(operator), "linestyle": "none", "marker": "o"}
            ax.plot(
                group["delta"],
                group[metric],
                markersize=4,
                label=group["label"].iloc[0],
                **style,
            )

        # Slope-2 reference through the smallest perturbation of the reference operator.
        reference = merged[merged["operator"] == "fem"].sort_values("delta")
        if not reference.empty:
            d0, r0 = reference["delta"].iloc[0], reference[metric].iloc[0]
            grid = np.linspace(merged["delta"].min(), merged["delta"].max(), 50)
            ax.plot(
                grid,
                r0 * (grid / d0) ** 2,
                color="#999999",
                linewidth=0.9,
                linestyle=":",
                label=r"linear operator, $\propto\|\delta\|^2$",
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\|\delta\|$, RMS change of the boundary datum [px]")
        ax.set_ylabel(_METRIC_AXIS[metric].replace(" difference", " response"))
        ax.legend(loc="upper left")
        return save(fig, out)
