"""Registration accuracy: Table 2 of the paper, and the statistics behind it.

Produces, for every operator and sequence, the per-frame landmark error curves
for the three point categories.  Everything downstream -- the table, the
frame-wise figure, the paired tests -- reads those curves, so the numbers in
the paper and the numbers in the figures cannot drift apart.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import sequences
from .fem.operator import FEMConfig
from .metrics.landmarks import POINT_KINDS, evaluate_sequence
from .metrics.stats import compare_paired, holm_correct
from .operators import Operator
from .runs import Run

__all__ = ["evaluate_operators", "accuracy_table", "significance_table"]


def evaluate_operators(
    operators: list[Operator],
    sources: list[str] | None = None,
    cfg: FEMConfig | None = None,
    device: str = "cpu",
    run: Run | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Per-frame landmark errors for every (operator, sequence, category).

    Returns a long-form frame with columns
    ``operator, label, sid, source, kind, frame, error``.
    """
    seqs = sequences.resolve(sources)
    records: list[dict] = []

    for seq in seqs:
        masks = sequences.load_masks(seq.source)
        landmarks = {k: sequences.load_landmarks(seq.source, k) for k in POINT_KINDS}

        for operator in operators:
            if progress:
                print(f"  {operator.name:24s} {seq.sid} ({seq.source})", flush=True)
            fields = operator.fields(seq.source, masks=masks, cfg=cfg, device=device)
            curves = evaluate_sequence(landmarks, fields)
            if run is not None:
                run.save_array(f"curves_{operator.name}_{seq.source}", **curves)
            for kind, curve in curves.items():
                records.extend(
                    {
                        "operator": operator.name,
                        "label": operator.label,
                        "sid": seq.sid,
                        "source": seq.source,
                        "kind": kind,
                        "frame": int(t),
                        "error": float(value),
                    }
                    for t, value in enumerate(curve)
                )

    return pd.DataFrame.from_records(records)


def accuracy_table(curves: pd.DataFrame) -> pd.DataFrame:
    """Table 2: mean error per operator, sequence and point category.

    The final ``mean`` column averages the three categories with equal weight,
    matching the published table.  It is therefore *not* weighted by the number
    of points in each category, which differ by two orders of magnitude
    (4 inner points against 864 line points in B1).
    """
    per_cell = (
        curves.groupby(["operator", "label", "sid", "kind"], as_index=False)["error"]
        .mean()
        .rename(columns={"error": "mean_error"})
    )
    wide = per_cell.pivot_table(
        index=["operator", "label"], columns=["sid", "kind"], values="mean_error"
    )

    per_kind = per_cell.groupby(["operator", "label", "kind"])["mean_error"].mean().unstack()
    for kind in POINT_KINDS:
        if kind in per_kind:
            wide[("mean", kind)] = per_kind[kind]
    wide[("mean", "all")] = per_kind[list(POINT_KINDS)].mean(axis=1)

    return wide.sort_index(axis=1).reset_index()


def significance_table(
    curves: pd.DataFrame,
    reference: str,
    others: list[str] | None = None,
    seed: int = 0,
    cluster: str | None = "sid",
    kinds: list[str] | None = None,
) -> pd.DataFrame:
    """Paired comparison of one operator against the others (stage E1.1).

    Pairing is over (sequence, frame, category) cells, which is the finest unit
    on which the operators saw identical inputs.  ``cluster`` names the column
    holding the *independent* unit, and defaults to the sequence: frames within
    a sequence are not independent, because the fields are composed along it.
    Passing ``cluster=None`` reverts to treating every frame as independent,
    which inflates significance and is only useful for showing that it does.

    ``kinds`` restricts the comparison to some point categories.  Doing one
    category at a time is more informative than the aggregate, because the
    categories move in opposite directions and largely cancel.
    """
    key = ["sid", "kind", "frame"]
    if kinds:
        curves = curves[curves["kind"].isin(kinds)]
    pivot = curves.pivot_table(index=key, columns="operator", values="error")
    if reference not in pivot:
        raise KeyError(f"reference operator {reference!r} not in {list(pivot.columns)}")

    targets = others or [c for c in pivot.columns if c != reference]
    comparisons = []
    for other in targets:
        both = pivot[[reference, other]].dropna()
        labels = (
            both.index.get_level_values(cluster).to_numpy() if cluster else None
        )
        comparisons.append(
            compare_paired(
                both[reference].to_numpy(),
                both[other].to_numpy(),
                name_a=reference,
                name_b=other,
                seed=seed,
                clusters=labels,
            )
        )
    holm_correct(comparisons)
    return pd.DataFrame([c.to_dict() for c in comparisons])


def summarise(table: pd.DataFrame) -> dict:
    """Headline numbers for the run summary."""
    means = table[[("operator", ""), ("mean", "all")]] if ("mean", "all") in table else None
    if means is None:
        return {}
    return {
        str(row[0]): round(float(row[1]), 4)
        for row in means.itertuples(index=False, name=None)
        if not np.isnan(row[1])
    }
