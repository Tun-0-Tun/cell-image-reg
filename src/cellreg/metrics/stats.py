"""Paired statistics for the accuracy comparison (stage E1.1 of the plan).

The differences between operators are a few hundredths of a pixel, so the
comparison has to say whether they are distinguishable at all.  Everything here
works on the per-frame error curves that ``eval-landmarks`` already stores; no
retraining is involved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

__all__ = ["PairedComparison", "compare_paired", "holm_correct"]


@dataclass
class PairedComparison:
    """One row of the paper's significance table."""

    name_a: str
    name_b: str
    n: int
    mean_difference: float  # mean(a - b); positive means a has the larger error
    ci_low: float
    ci_high: float
    p_value: float
    p_adjusted: float | None = None
    test: str = "wilcoxon"

    @property
    def significant(self) -> bool:
        p = self.p_adjusted if self.p_adjusted is not None else self.p_value
        return p < 0.05

    def interpretation(self) -> str:
        if self.significant:
            direction = "higher" if self.mean_difference > 0 else "lower"
            return f"{self.name_a} error significantly {direction} than {self.name_b}"
        return "statistically comparable"

    def to_dict(self) -> dict:
        return asdict(self) | {"interpretation": self.interpretation()}


def compare_paired(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    name_a: str = "A",
    name_b: str = "B",
    n_boot: int = 10_000,
    seed: int = 0,
) -> PairedComparison:
    """Paired Wilcoxon signed-rank test plus a bootstrap CI of the mean difference.

    ``errors_a`` and ``errors_b`` are per-frame errors of two methods on the
    same frames, in the same order.  The confidence interval is a percentile
    bootstrap over frames, which makes no normality assumption.
    """
    from scipy.stats import wilcoxon

    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired inputs must match, got {a.shape} vs {b.shape}")

    diff = a - b
    if np.allclose(diff, 0):
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    return PairedComparison(
        name_a=name_a,
        name_b=name_b,
        n=len(diff),
        mean_difference=float(diff.mean()),
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=p,
    )


def holm_correct(comparisons: list[PairedComparison]) -> list[PairedComparison]:
    """Holm-Bonferroni adjustment across a family of comparisons, in place."""
    order = sorted(range(len(comparisons)), key=lambda i: comparisons[i].p_value)
    m = len(comparisons)
    running = 0.0
    for rank, i in enumerate(order):
        adjusted = min(1.0, (m - rank) * comparisons[i].p_value)
        running = max(running, adjusted)  # enforce monotonicity
        comparisons[i].p_adjusted = running
    return comparisons
