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
    n_observations: int = 0  # paired cells behind the n independent units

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
    clusters: np.ndarray | None = None,
) -> PairedComparison:
    """Paired Wilcoxon signed-rank test plus a bootstrap CI of the mean difference.

    ``errors_a`` and ``errors_b`` are per-frame errors of two methods on the
    same frames, in the same order.

    ``clusters`` labels the independent units.  **Pass it.**  The per-frame
    errors of one sequence are not independent observations: the displacement
    fields are composed along the sequence, so an error at frame ``t`` is
    carried into every later frame.  Treating 145 such frames as 145
    independent samples is pseudo-replication, and it makes both the p-value
    and the confidence interval far too optimistic.  With ``clusters`` the
    bootstrap resamples whole sequences, which is the honest interval; the
    Wilcoxon p-value is then computed on the per-cluster means, so its sample
    size is the number of sequences, not the number of frames.

    With four sequences a two-sided signed-rank test cannot go below p = 0.125,
    so it can never reach significance.  That is a true statement about the
    data, not a defect of the test: four sequences cannot establish a
    difference of a few hundredths of a pixel.
    """
    from scipy.stats import wilcoxon

    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired inputs must match, got {a.shape} vs {b.shape}")

    diff = a - b
    rng = np.random.default_rng(seed)

    if clusters is None:
        tested = diff
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boot = diff[idx].mean(axis=1)
    else:
        labels = np.asarray(clusters)
        if labels.shape != diff.shape:
            raise ValueError("clusters must have one label per paired observation")
        groups = [diff[labels == u] for u in np.unique(labels)]
        tested = np.array([g.mean() for g in groups])
        # Resample whole clusters, keeping every observation inside one.
        picks = rng.integers(0, len(groups), size=(n_boot, len(groups)))
        boot = np.array(
            [np.concatenate([groups[i] for i in row]).mean() for row in picks]
        )

    if np.allclose(tested, 0) or len(tested) < 2:
        p = 1.0
    else:
        p = float(wilcoxon(tested, zero_method="wilcox").pvalue)

    lo, hi = np.percentile(boot, [2.5, 97.5])

    return PairedComparison(
        name_a=name_a,
        name_b=name_b,
        n=len(tested),
        mean_difference=float(diff.mean()),
        n_observations=len(diff),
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
