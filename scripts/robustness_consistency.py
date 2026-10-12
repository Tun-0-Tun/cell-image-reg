"""Per-family robustness table and sequence-level consistency against FEM.

Four sequences are the independent units, so no p-value is computed: a test on
four pairs cannot go below p=0.125.  Instead report, for each operator and
perturbation family, the EPE averaged over the family's perturbations, then
over sequences (SD across sequences), and in how many of the sequences the
operator deviates less than FEM.

usage: python scripts/robustness_consistency.py runs/robustness-intersection-v2 [metric]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

FAMILIES = {
    "N±1": ["N-1", "N+1"], "N±2": ["N-2", "N+2"], "N±3": ["N-3", "N+3"],
    "T1,T2": ["T1", "T2"], "T3,T4": ["T3", "T4"], "NL1-NL3": ["NL1", "NL2", "NL3"],
}

run = Path(sys.argv[1])
metric = sys.argv[2] if len(sys.argv) > 2 else "epe"
raw = pd.read_csv(run / "artifacts" / "robustness_raw.csv")

rows = []
for family, labels in FAMILIES.items():
    per_seq = raw[raw.perturbation_label.isin(labels)].groupby(["operator", "sid"])[metric].mean().unstack(0)
    for op in per_seq.columns:
        mean, sd = per_seq[op].mean(), per_seq[op].std()
        row = {"family": family, "operator": op, metric: f"{mean:.3f} ({sd:.3f})"}
        if op != "fem":
            less = int((per_seq[op] < per_seq["fem"]).sum())
            row["less than FEM"] = f"{less}/{len(per_seq)}"
        rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(run / "artifacts" / f"consistency_{metric}.csv", index=False)
print(table.pivot(index="family", columns="operator", values=metric).reindex(FAMILIES).to_string())
print()
print(table.dropna().pivot(index="family", columns="operator", values="less than FEM").reindex(FAMILIES).to_string())
