"""Tables and figures for block 2 of the mechanism plan: an operator trained on synthetic nuclei.

Reads stored runs only and writes to ``results/synthetic/``:

    calibration.pdf     datum spectrum along the contour, real vs synthetic
                        (x/y components as smooth_boundary sees them, and normal)
    accuracy.csv        per sequence (mean of I/B/L) and I/B/L/all means:
                        FEM, FEM-S(8), U-NO (LOSO), U-NO synthetic (frame), (128 grid)
    robustness_epe.csv  Table 5 layout for the synthetic models
    depth_T3.csv        deviation by depth on T3

    uv run python scripts/synthetic_report.py

Runs: synth-calibration, synth-landmarks, synth-robustness, synth-depth (stage
`synthetic` of run_server.sh) and eval-loso-uno-*.  Missing parts are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from filtered_fem_report import FAMILIES, ROOT, SEQUENCES, artifact

sys.path.insert(0, str(ROOT / "src"))

from cellreg.eval_accuracy import accuracy_table  # noqa: E402


def figure_calibration(spectrum: pd.DataFrame, out: Path) -> None:
    from cellreg.figures.style import COLUMN_WIDTH_IN, rc, save

    with rc() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH_IN, 2.4), sharey=True,
                                 layout="constrained")
        for ax, part, title in ((axes[0], "xy", "(a) x/y components"),
                                (axes[1], "normal", "(b) normal component")):
            ax.plot(spectrum.m, spectrum[f"real_{part}"], color="0.15", marker="o",
                    markersize=2.5, label="real, neighbouring frames")
            ax.plot(spectrum.m, spectrum[f"synthetic_{part}"], color="#0072B2", linestyle="--",
                    label="synthetic, calibrated")
            ax.axvline(8.5, color="0.8", linewidth=0.6)
            ax.set_yscale("log")
            ax.set_xlabel(f"{title}: contour harmonic m")
        axes[0].set_ylabel("mean-square displacement [px²]")
        axes[0].legend(frameon=False, fontsize=7)
        save(fig, out)


def accuracy(eval_run: str) -> pd.DataFrame:
    curves = artifact(eval_run, "error_curves")
    loso = pd.concat([artifact(f"eval-loso-uno-{s}", "error_curves") for s in SEQUENCES.values()])
    loso = loso[loso.operator.str.startswith("uno@")].assign(operator="uno_loso", label="U-NO (LOSO)")
    both = pd.concat([curves, loso], ignore_index=True)
    labels = both.drop_duplicates("operator").set_index("operator").label
    per_seq = (both.groupby(["operator", "sid", "kind"]).error.mean()
               .groupby(["operator", "sid"]).mean().unstack("sid"))
    table = accuracy_table(both)
    means = pd.DataFrame({k: table[("mean", k)].to_numpy() for k in ("I", "B", "L", "all")},
                         index=table[("operator", "")])
    out = per_seq.join(means)
    out.insert(0, "label", labels.reindex(out.index))
    out["mean over sequences ± SD"] = [f"{per_seq.loc[o].mean():.2f} ± {per_seq.loc[o].std():.2f}"
                                       for o in out.index]
    return out.reset_index()


def robustness(run: str) -> pd.DataFrame:
    raw = artifact(run, "robustness_raw")
    rows = []
    for family, labels in FAMILIES.items():
        per_seq = (raw[raw.perturbation_label.isin(labels)]
                   .groupby(["operator", "sid"]).epe.mean().unstack(0))
        for op in per_seq:
            rows.append({"family": family, "operator": op, "mean": per_seq[op].mean(),
                         "sd": per_seq[op].std(), "below_fem": int((per_seq[op] < per_seq["fem"]).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "results" / "synthetic"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sections = (
        ("calibration", lambda: figure_calibration(artifact("synth-calibration", "spectrum"),
                                                   out / "calibration")),
        ("accuracy", lambda: accuracy("synth-landmarks")),
        ("robustness_epe", lambda: robustness("synth-robustness")),
        ("depth_T3", lambda: (lambda d: d[d.perturbation_label == "T3"].pivot_table(
            index="label", columns="depth_min", values="deviation").reset_index())(
            artifact("synth-depth", "depth_profile").groupby(
                ["perturbation_label", "depth_min", "label"], as_index=False).deviation.mean())),
    )
    for name, make in sections:
        try:
            table = make()
        except FileNotFoundError as error:
            print(f"skipped {name}: {error}")
            continue
        if table is not None:
            table.to_csv(out / f"{name}.csv", index=False)
            print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
