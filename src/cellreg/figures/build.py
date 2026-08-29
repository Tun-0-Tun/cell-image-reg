"""Rebuild the manuscript figures from stored run artifacts.

Each figure names the run kind it needs.  With no run id given, the most recent
finished run of that kind is used, so `cellreg figures all` works right after
the evaluation commands with no bookkeeping.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import paths, runs
from . import paper

__all__ = ["FIGURES", "build_figures"]

#: figure name -> (run kind it needs, artifact file)
FIGURES = {
    "points": (None, None),
    "error_curves": ("eval", "error_curves.csv"),
    "perturbation_response": ("robustness", "robustness_difference.csv"),
    "alpha_response": ("robustness", "robustness_difference.csv"),
    "alpha_vs_k": ("robustness", "robustness_difference.csv"),
    "response_vs_delta": ("robustness", "robustness.csv"),
}


def _artifact(kind: str, filename: str, run_id: str | None) -> pd.DataFrame:
    run_id = run_id or runs.find_run(kind)
    if run_id is None:
        raise FileNotFoundError(
            f"no finished {kind!r} run found; run the matching cellreg command first"
        )
    path = runs.load_run(run_id)["dir"] / "artifacts" / filename
    if not path.exists():
        raise FileNotFoundError(f"run {run_id} has no {filename}")
    return pd.read_csv(path)


def build_figures(
    which: list[str] | None = None,
    out_dir: Path | None = None,
    eval_run: str | None = None,
    robustness_run: str | None = None,
    severity_run: str | None = None,
    pixel_size_um: float | None = None,
) -> list[Path]:
    """Build the requested figures; returns every file written."""
    out_dir = Path(out_dir or paths.RESULTS / "figures")
    names = list(FIGURES) if not which or which == ["all"] else list(which)

    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise KeyError(f"unknown figure(s) {unknown}; known: {sorted(FIGURES)}")

    written: list[Path] = []
    for name in names:
        try:
            written += _build_one(
                name, out_dir, eval_run, robustness_run, severity_run, pixel_size_um
            )
        except FileNotFoundError as error:
            print(f"skipping {name}: {error}")
    return written


def _build_one(
    name: str,
    out_dir: Path,
    eval_run: str | None,
    robustness_run: str | None,
    severity_run: str | None,
    pixel_size_um: float | None,
) -> list[Path]:
    out = out_dir / name

    if name == "points":
        from .. import sequences

        seq = next(s for s in sequences.SEQUENCES if s.exists())
        return paper.fig_point_categories(seq.source, out, pixel_size_um=pixel_size_um)

    if name == "error_curves":
        curves = _artifact("eval", "error_curves.csv", eval_run)
        return paper.fig_error_curves(curves, out)

    difference = _artifact("robustness", "robustness_difference.csv", robustness_run)
    if name == "perturbation_response":
        return paper.fig_perturbation_response(difference, out)

    severity = _artifact("severity", "severity.csv", severity_run)
    if name == "alpha_response":
        return paper.fig_alpha_response(difference, severity, out, k=3.0)
    if name == "alpha_vs_k":
        return paper.fig_alpha_vs_k(difference, severity, out)
    if name == "response_vs_delta":
        robustness = _artifact("robustness", "robustness.csv", robustness_run)
        if "delta" not in severity:
            raise FileNotFoundError(
                "the severity run predates the delta measurement; re-run `cellreg severity`"
            )
        return paper.fig_response_vs_delta(robustness, severity, out)

    raise KeyError(name)  # pragma: no cover
