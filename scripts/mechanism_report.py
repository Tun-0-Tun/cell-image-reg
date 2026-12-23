"""Tables and figures for block 1 of the mechanism plan: what U-NO learns, epoch by epoch.

Reads stored runs only and writes to ``results/mechanism/``:

    epochs.csv        epoch: train/val loss, landmark error I/B/L/all,
                      high-harmonic share and band errors along the contour
    epochs.pdf        (a) loss, (b) error on I/B/L, (c) high-harmonic share,
                      with FEM and FEM-S(8) as horizontal lines
    transfer.csv      H(m) for every checkpoint, the final seeds and FEM-S/FEM-T
    transfer.pdf      H(m), early to late epochs
    modes.csv         the mode sweep: accuracy and robustness on the corrected masks

    uv run python scripts/mechanism_report.py

Runs: train-uno-epochs, epochs-landmarks, epochs-spectrum (stage `mechanism` of
run_server.sh), ffem-accuracy, modes-table2, modes-robustness-v2.  Missing
parts are skipped with a message.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from filtered_fem_report import FAMILIES, ROOT, artifact

sys.path.insert(0, str(ROOT / "src"))

from cellreg.eval_accuracy import accuracy_table  # noqa: E402

CUT = 8  # the band edge used by the spectrum run


def run_dir(run: str) -> Path:
    for base in (ROOT / "runs", ROOT / "results"):
        if (base / run).is_dir():
            return base / run
    raise FileNotFoundError(f"run {run!r}")


def means(curves: pd.DataFrame) -> pd.DataFrame:
    """operator -> I, B, L, all (Table 2 means)."""
    table = accuracy_table(curves)
    return pd.DataFrame({
        "operator": table[("operator", "")],
        **{k: table[("mean", k)] for k in ("I", "B", "L", "all")},
    }).set_index("operator")


def epoch_of(name: str) -> int | None:
    """``model@run:N`` -> N; anything else (``fem_smooth:8`` included) -> None."""
    tail = name.rsplit(":", 1)
    return int(tail[1]) if "@" in name and len(tail) == 2 and tail[1].isdigit() else None


def epochs_table(train_run: str, eval_run: str, spectrum_run: str) -> pd.DataFrame:
    log = pd.read_json(run_dir(train_run) / "metrics.jsonl", lines=True)
    log["epoch"] += 1  # 1-based, like --save-epochs
    table = log[["epoch", "train_loss", "val_loss"]].set_index("epoch")

    accuracy = means(artifact(eval_run, "error_curves"))
    accuracy = accuracy[[epoch_of(o) is not None for o in accuracy.index]]
    accuracy.index = [epoch_of(o) for o in accuracy.index]
    table = table.join(accuracy, how="left")

    bands = artifact(spectrum_run, "bands")
    bands = bands[bands.operator.map(epoch_of).notna()]
    bands.index = bands.operator.map(epoch_of).astype(int)
    table = table.join(bands[["hi_frac_pred", "hi_frac_fem", "err_lo", "err_hi"]], how="left")
    return table.rename_axis("epoch").reset_index()


def references(spectrum_run: str) -> dict[str, dict[str, float]]:
    """FEM and FEM-S(8): landmark error and contour high-harmonic share."""
    accuracy = means(artifact("ffem-accuracy", "error_curves"))
    bands = artifact(spectrum_run, "bands").set_index("operator")
    out = {}
    for name, label in (("fem", "FEM"), ("fem_smooth:8", "FEM-S(8)")):
        row = accuracy.loc[name].to_dict()
        row["hi_frac"] = bands.loc[name, "hi_frac_pred"] if name in bands.index else np.nan
        out[label] = row
    return out


def figure_epochs(table: pd.DataFrame, refs: dict, out: Path) -> None:
    from cellreg.figures.style import CATEGORY_COLOR, CATEGORY_NAME, COLUMN_WIDTH_IN, rc, save

    with rc() as plt:
        fig, axes = plt.subplots(1, 3, figsize=(COLUMN_WIDTH_IN, 2.3), layout="constrained")
        ax = axes[0]
        ax.plot(table.epoch, table.train_loss, color="0.2", label="train")
        ax.plot(table.epoch, table.val_loss, color="0.6", label="val")
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlabel("(a) epoch")
        ax.set_ylabel("MSE to FEM")
        ax.legend(frameon=False)

        ax = axes[1]
        points = table.dropna(subset=["B"])
        for kind in ("I", "B", "L"):
            color = CATEGORY_COLOR[kind]
            ax.plot(points.epoch, points[kind], color=color, marker="o", markersize=3,
                    label=CATEGORY_NAME[kind])
            ax.axhline(refs["FEM"][kind], color=color, linewidth=0.8, alpha=0.5)
            ax.axhline(refs["FEM-S(8)"][kind], color=color, linewidth=0.9, linestyle="--")
        ax.set_xscale("log")
        ax.set_xlabel("(b) epoch")
        ax.set_ylabel("landmark error [px]")

        ax = axes[2]
        # after one epoch the output is ~0, so its spectral shares mean nothing
        points = table.dropna(subset=["hi_frac_pred"]).query("epoch > 1")
        ax.plot(points.epoch, points.hi_frac_pred, color="0.2", marker="o", markersize=3)
        ax.axhline(refs["FEM"]["hi_frac"], color="0.2", linewidth=0.8, alpha=0.5)
        ax.axhline(refs["FEM-S(8)"]["hi_frac"], color="0.2", linewidth=0.9, linestyle="--")
        ax.set_xscale("log")
        ax.set_xlabel("(c) epoch")
        ax.set_ylabel(f"energy share above m = {CUT}")

        from matplotlib.lines import Line2D

        handles = axes[1].get_legend_handles_labels()[0] + [
            Line2D([], [], color="grey", alpha=0.5, linewidth=0.8, label="FEM"),
            Line2D([], [], color="grey", linestyle="--", label="FEM-S(8)"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
        save(fig, out)


def figure_transfer(spectrum: pd.DataFrame, out: Path) -> None:
    from cellreg.figures.style import COLUMN_WIDTH_IN, rc, save

    epochs = spectrum[spectrum.operator.map(epoch_of).notna()]
    order = sorted(epochs.operator.unique(), key=epoch_of)
    with rc() as plt:
        import matplotlib as mpl

        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN / 2, 2.4), layout="constrained")
        cmap = mpl.colormaps["Blues"]
        for n, name in enumerate(order):
            curve = epochs[epochs.operator == name]
            ax.plot(curve.m, curve.transfer, color=cmap(0.3 + 0.7 * n / max(len(order) - 1, 1)),
                    linewidth=1,
                    label=(f"U-NO, epochs {epoch_of(order[0])}–{epoch_of(name)}\n(light → dark)"
                           if n == len(order) - 1 else None))
        for name, style in (("fem_smooth:8", "--"), ("fem_trunc:16", ":")):
            curve = spectrum[spectrum.operator == name]
            if len(curve):
                ax.plot(curve.m, curve.transfer, color="0.3", linestyle=style, linewidth=1,
                        label=curve.label.iloc[0])
        ax.axhline(1, color="0.6", linewidth=0.6)
        ax.axvline(CUT + 0.5, color="0.8", linewidth=0.6)
        ax.set_xlim(0, spectrum.m.max())
        ax.set_xlabel("contour harmonic m")
        ax.set_ylabel("H(m) relative to FEM")
        ax.legend(frameon=False, fontsize=7, loc="center right")
        save(fig, out)


def modes_table() -> pd.DataFrame:
    accuracy = means(artifact("modes-table2", "error_curves"))
    raw = artifact("modes-robustness-v2", "robustness_raw")
    rows = []
    for op, acc in accuracy.iterrows():
        row = {"operator": op, **acc.round(3).to_dict()}
        if "@" in op:
            summary = run_dir(op.split("@", 1)[1]) / "summary.json"
            if summary.exists():
                row["n_params"] = json.loads(summary.read_text()).get("n_params")
        for family, labels in FAMILIES.items():
            sub = raw[(raw.operator == op) & raw.perturbation_label.isin(labels)]
            row[f"epe {family}"] = round(sub.groupby("sid").epe.mean().mean(), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-run", default="train-uno-epochs")
    parser.add_argument("--eval-run", default="epochs-landmarks")
    parser.add_argument("--spectrum-run", default="epochs-spectrum")
    parser.add_argument("--out", default=str(ROOT / "results" / "mechanism"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        table = epochs_table(args.train_run, args.eval_run, args.spectrum_run)
        table.to_csv(out / "epochs.csv", index=False)
        print(table.dropna(subset=["B"]).round(4).to_string(index=False))
        figure_epochs(table, references(args.spectrum_run), out / "epochs")

        spectrum = artifact(args.spectrum_run, "spectrum")
        spectrum.to_csv(out / "transfer.csv", index=False)
        print("\nH(m):")
        print(spectrum[spectrum.m.isin([1, 2, 4, 8, 12, 16, 24, 50])]
              .pivot(index="operator", columns="m", values="transfer").round(3).to_string())
        figure_transfer(spectrum, out / "transfer")
    except FileNotFoundError as error:
        print(f"skipped the epoch study: {error} (stage `mechanism` not finished?)")

    try:
        modes = modes_table()
        modes.to_csv(out / "modes.csv", index=False)
        print("\n" + modes.to_string(index=False))
    except FileNotFoundError as error:
        print(f"skipped the mode sweep: {error}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
