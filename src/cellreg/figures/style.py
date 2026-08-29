"""One visual language for every figure in the paper.

The constraints come from the journal and from the review notes on the current
figures: vector output, tick labels no smaller than 8 pt at a 17 cm column,
one colour per operator held across all figures, and every figure readable in
greyscale.  So operators are separated by *line style and marker*, categories
by colour, and no identifier from the code ever reaches an axis label.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

__all__ = [
    "COLUMN_WIDTH_IN",
    "OPERATOR_COLOR",
    "OPERATOR_STYLE",
    "CATEGORY_COLOR",
    "CATEGORY_NAME",
    "FAMILY_COLOR",
    "rc",
    "save",
]

#: MDPI single column is about 17 cm.
COLUMN_WIDTH_IN = 6.7

#: Colour-blind-safe qualitative palette (Okabe-Ito).
OPERATOR_COLOR = {
    "fem": "#000000",
    "uno": "#0072B2",
    "fno_small": "#E69F00",
    "fno_large": "#D55E00",
    "fno_intensity_small": "#009E73",
    "fno_intensity_large": "#56B4E9",
    "fno_intensity_channel": "#CC79A7",
}

#: Line style carries the operator, so the figures survive greyscale printing.
OPERATOR_STYLE = {
    "fem": dict(linestyle="-", marker="", linewidth=1.4),
    "uno": dict(linestyle="--", marker="", linewidth=1.4),
    "fno_small": dict(linestyle=":", marker="", linewidth=1.4),
    "fno_large": dict(linestyle="-.", marker="", linewidth=1.4),
    "fno_intensity_small": dict(linestyle=(0, (3, 1, 1, 1)), marker="", linewidth=1.4),
    "fno_intensity_large": dict(linestyle=(0, (5, 1)), marker="", linewidth=1.4),
    "fno_intensity_channel": dict(linestyle=(0, (1, 1)), marker="", linewidth=1.4),
}

CATEGORY_COLOR = {"I": "#0072B2", "B": "#D55E00", "L": "#009E73"}
CATEGORY_NAME = {
    "I": "Inner points",
    "B": "Boundary points",
    "L": "Line points",
}

FAMILY_COLOR = {
    "normal": "#0072B2",
    "trigonometric": "#D55E00",
    "nonlinear": "#009E73",
}

_RC = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "pdf.fonttype": 42,  # embed TrueType, not Type 3: MDPI rejects Type 3
    "ps.fonttype": 42,
}


@contextmanager
def rc():
    """Apply the project style for the duration of a figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(_RC):
        yield plt


def operator_kwargs(name: str) -> dict:
    """Colour and line style for an operator, falling back gracefully."""
    base = name.split("@")[0]
    return {
        "color": OPERATOR_COLOR.get(base, "#555555"),
        **OPERATOR_STYLE.get(base, dict(linestyle="-", linewidth=1.4)),
    }


def save(fig, path: Path, also_png: bool = True) -> list[Path]:
    """Write a figure as PDF (for the manuscript) and PNG (for quick viewing)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # `bbox_inches="tight"` fights with constrained layout, which already
    # reserves room for outside legends.
    tight = None if fig.get_layout_engine() is not None else "tight"

    written = []
    pdf = path.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches=tight)
    written.append(pdf)
    if also_png:
        png = path.with_suffix(".png")
        fig.savefig(png, bbox_inches=tight)
        written.append(png)
    fig.clf()
    return written
