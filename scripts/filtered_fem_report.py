"""Tables and figure for the filtered-FEM baselines FEM-T(K) and FEM-S(M).

Reads only stored run tables (no recomputation) and writes to
``results/filtered-fem/``:

    accuracy_full.csv        Table 2 layout, every operator, B1-B4 x I/B/L
    accuracy_summary.csv     Table 2 means (I, B, L, all)
    loso.csv                 per-sequence error: FEM, U-NO (LOSO), FEM-T(24), best FEM-S
    significance.csv         every baseline against FEM, U-NO s0 and the 3-seed U-NO mean
    robustness_<metric>.csv  Table 5 layout (family mean (SD over sequences), k/4 below FEM)
    depth_profile.csv        mean deviation by depth bin
    landmark_vs_filter.pdf   error on I/B/L against K and M, FEM and U-NO as lines

    uv run python scripts/filtered_fem_report.py [--seeds-run seeds-table2]

The U-NO and FNO rows come from the server runs (table2, robustness-intersection-v2,
depth-profile-v2); the FEM rows come from the ffem-* runs, wherever they were made.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cellreg.eval_accuracy import accuracy_table  # noqa: E402
from cellreg.metrics.stats import compare_paired, holm_correct  # noqa: E402

UNO, FNO = "uno@train-uno-s0", "fno_small@train-fno_small-s0"
SEEDS = ("uno@train-uno-s1", "uno@train-uno-s2")
UNO3 = "uno_mean3"
KS = (8, 12, 16, 24, 32, "inf")
MS = (2, 4, 8, 16, "inf")
TRUNC = [f"fem_trunc:{k}" for k in KS]
SMOOTH = [f"fem_smooth:{m}" for m in MS]
LABELS = {"fem": "FEM", UNO: "U-NO (seed 0)", UNO3: "U-NO (mean of 3 seeds)", FNO: "FNO (small)"}
LABELS |= {f"fem_trunc:{k}": f"FEM-T({'∞' if k == 'inf' else k})" for k in KS}
LABELS |= {f"fem_smooth:{m}": f"FEM-S({'∞' if m == 'inf' else m})" for m in MS}
FAMILIES = {
    "N±1": ["N-1", "N+1"], "N±2": ["N-2", "N+2"], "N±3": ["N-3", "N+3"],
    "T1,T2": ["T1", "T2"], "T3,T4": ["T3", "T4"], "NL1-NL3": ["NL1", "NL2", "NL3"],
}
SEQUENCES = {"B1": "Series015", "B2": "Series020-021", "B3": "Series036", "B4": "Series060"}


def artifact(run: str, name: str) -> pd.DataFrame:
    for base in (ROOT / "runs", ROOT / "results"):
        path = base / run / "artifacts" / f"{name}.csv"
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError(f"{name}.csv of run {run!r}")


def label(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(label=frame["operator"].map(LABELS))


def curves(seeds_run: str | None) -> pd.DataFrame:
    """FEM rows from ffem-accuracy; U-NO/FNO from table2; U-NO seeds 1-2 if evaluated."""
    ffem = artifact("ffem-accuracy", "error_curves")
    server = artifact("table2", "error_curves")
    parts = [ffem, server[server.operator.isin([UNO, FNO])]]
    if seeds_run:
        seeds = artifact(seeds_run, "error_curves")
        parts.append(seeds[seeds.operator.isin(SEEDS)])
    table = pd.concat(parts, ignore_index=True)
    if seeds_run:
        key = ["sid", "source", "kind", "frame"]
        mean3 = (table[table.operator.isin((UNO, *SEEDS))]
                 .groupby(key, as_index=False)["error"].mean().assign(operator=UNO3))
        assert len(mean3) == (table.operator == UNO).sum(), "seed runs cover other frames"
        table = pd.concat([table, mean3], ignore_index=True)
    return label(table)


def significance(curves_: pd.DataFrame, baselines: list[str]) -> pd.DataFrame:
    """Baseline minus comparator, clustered by sequence; Holm within (comparator, kind)."""
    rows = []
    pivot = curves_.pivot_table(index=["sid", "kind", "frame"], columns="operator", values="error")
    for comparator in [c for c in ("fem", UNO, UNO3) if c in pivot]:
        for kind in ("all", "I", "B", "L"):
            sub = pivot if kind == "all" else pivot.xs(kind, level="kind", drop_level=False)
            family = []
            for op in baselines:
                if op == comparator:
                    continue
                both = sub[[op, comparator]].dropna()
                sids = both.index.get_level_values("sid").to_numpy()
                result = compare_paired(both[op].to_numpy(), both[comparator].to_numpy(),
                                        name_a=op, name_b=comparator, clusters=sids)
                per_seq = (both[op] - both[comparator]).groupby(level="sid").mean()
                family.append((result, int((per_seq < 0).sum())))
            holm_correct([r for r, _ in family])
            rows += [r.to_dict() | {"kinds": kind, "sequences_lower": f"{k}/{len(per_seq)}"}
                     for r, k in family]
    table = pd.DataFrame(rows).rename(columns={"name_a": "baseline", "name_b": "comparator"})
    table.insert(1, "baseline_label", table.baseline.map(LABELS))
    table.insert(3, "comparator_label", table.comparator.map(LABELS))
    return table.drop(columns=["interpretation"])


def loso(curves_: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    held_out = pd.concat([artifact(f"eval-loso-uno-{s}", "error_curves") for s in SEQUENCES.values()])
    held_out = held_out[held_out.operator.str.startswith("uno@")].assign(operator="uno_loso")
    best_s = summary[summary.operator.isin(SMOOTH)].sort_values("B").operator.iloc[0]
    ops = {"fem": "FEM", "uno_loso": "U-NO (LOSO)", "fem_trunc:24": "FEM-T(24)",
           best_s: f"{LABELS[best_s]} (best on B, chosen on the test set)"}
    both = pd.concat([curves_[curves_.operator.isin(ops)], held_out])
    per_seq = (both.groupby(["operator", "sid", "kind"]).error.mean()  # per-sequence cell
               .groupby(["operator", "sid"]).mean().unstack(0)[list(ops)].rename(columns=ops))
    per_seq.loc["Mean ± SD"] = [f"{per_seq[c].mean():.2f} ± {per_seq[c].std():.2f}" for c in per_seq]
    return per_seq.map(lambda v: f"{v:.2f}" if isinstance(v, float) else v).reset_index()


def robustness(metric: str) -> pd.DataFrame:
    ffem = artifact("ffem-robustness", "robustness_raw")
    server = artifact("robustness-intersection-v2", "robustness_raw")
    raw = pd.concat([ffem, server[server.operator.isin([UNO, FNO])]])
    order = ["fem", UNO, FNO, *TRUNC[:-1], *SMOOTH[:-1]]
    rows = []
    for family, labels in FAMILIES.items():
        per_seq = (raw[raw.perturbation_label.isin(labels)]
                   .groupby(["operator", "sid"])[metric].mean().unstack(0))
        for op in order:
            rows.append({"family": family, "operator": op, "label": LABELS[op],
                         "mean": per_seq[op].mean(), "sd": per_seq[op].std(),
                         "below_fem": int((per_seq[op] < per_seq["fem"]).sum())})
    return pd.DataFrame(rows)


def depth() -> pd.DataFrame:
    ffem = artifact("ffem-depth", "depth_profile")
    server = artifact("depth-profile-v2", "depth_profile")
    parts = [ffem, server[server.operator.isin([UNO, FNO])]]
    try:  # U-NO seeds 1-2, `run_server.sh filtered` step ffem-depth-seeds
        parts.append(artifact("ffem-depth-seeds", "depth_profile"))
    except FileNotFoundError:
        pass
    key = ["perturbation_label", "depth_min", "depth_max"]
    table = pd.concat(parts).groupby([*key, "operator"], as_index=False).deviation.mean()
    seeds = table[table.operator.isin((UNO, *SEEDS))]
    if seeds.operator.nunique() == 3:
        table = pd.concat([table, seeds.groupby(key, as_index=False).deviation.mean()
                           .assign(operator=UNO3)])
    table = table[~table.operator.isin(SEEDS)]
    return label(table)


def figure(summary: pd.DataFrame, out: Path) -> None:
    from cellreg.figures.style import CATEGORY_COLOR, CATEGORY_NAME, COLUMN_WIDTH_IN, rc, save

    by_op = summary.set_index("operator")
    reference = UNO3 if UNO3 in by_op.index else UNO
    with rc() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH_IN, 2.6), sharey=True,
                                 layout="constrained")
        for ax, ops, values, title in (
            (axes[0], TRUNC, KS, "(a) FEM-T: Fourier modes K"),
            (axes[1], SMOOTH, MS, "(b) FEM-S: contour harmonics M"),
        ):
            x = np.arange(len(values))
            for kind in ("I", "B", "L"):
                color = CATEGORY_COLOR[kind]
                ax.plot(x, by_op.loc[ops, kind], color=color, marker="o", markersize=4,
                        label=CATEGORY_NAME[kind])
                ax.axhline(by_op.loc["fem", kind], color=color, linestyle="-", linewidth=0.8,
                           alpha=0.5)
                ax.axhline(by_op.loc[reference, kind], color=color, linestyle="--", linewidth=0.9)
            ax.set_xticks(x, [("∞" if v == "inf" else str(v)) for v in values])
            ax.set_xlabel(title)
        axes[0].set_ylabel("Mean landmark error [px]")
        from matplotlib.lines import Line2D

        handles = axes[0].get_legend_handles_labels()[0] + [
            Line2D([], [], color="grey", alpha=0.5, linewidth=0.8, label="FEM"),
            Line2D([], [], color="grey", linestyle="--", label=LABELS[reference]),
        ]
        fig.legend(handles=handles, loc="outside right center")
        save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds-run", help="eval run with uno@train-uno-s1/s2 (server)")
    parser.add_argument("--out", default=str(ROOT / "results" / "filtered-fem"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = curves(args.seeds_run)
    full = accuracy_table(data)
    full.to_csv(out / "accuracy_full.csv", index=False)
    order = ["fem", UNO, UNO3, FNO, *TRUNC, *SMOOTH]
    summary = pd.DataFrame({
        "operator": full[("operator", "")],
        "label": full[("operator", "")].map(LABELS),
        **{k: full[("mean", k)] for k in ("I", "B", "L", "all")},
    })
    summary = summary.set_index("operator").reindex([o for o in order if o in set(summary.operator)])
    summary = summary.reset_index()
    summary.to_csv(out / "accuracy_summary.csv", index=False)
    print(summary.round(2).to_string(index=False))

    for op in ("fem_trunc:inf", "fem_smooth:inf"):  # correctness check
        diff = data[data.operator == op].error.to_numpy() - data[data.operator == "fem"].error.to_numpy()
        assert np.abs(diff).max() == 0, f"{op} does not reproduce FEM"

    sig = significance(data, [*TRUNC[:-1], *SMOOTH[:-1]])
    sig.to_csv(out / "significance.csv", index=False)
    print(sig[sig.kinds == "all"][["baseline_label", "comparator_label", "mean_difference",
                                   "ci_low", "ci_high", "p_value", "sequences_lower"]]
          .round(3).to_string(index=False))

    table = loso(data, summary)
    table.to_csv(out / "loso.csv", index=False)
    print(table.to_string(index=False))

    figure(summary, out / "landmark_vs_filter")

    # Robustness and depth come later in `run_server.sh filtered`; report what exists.
    try:
        for metric in ("epe", "mse", "jde"):
            rob = robustness(metric)
            rob.to_csv(out / f"robustness_{metric}.csv", index=False)
            if metric == "epe":
                wide = rob.assign(v=rob["mean"].map("{:.3f}".format) + " ("
                                  + rob.sd.map("{:.3f}".format) + ") "
                                  + rob.below_fem.astype(str) + "/4")
                print(wide.pivot(index="label", columns="family", values="v")
                      .reindex(index=rob.label.unique(), columns=list(FAMILIES)).to_string())
        depth().to_csv(out / "depth_profile.csv", index=False)
    except FileNotFoundError as error:
        print(f"\nskipped robustness/depth: {error} (run not finished yet?)")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
