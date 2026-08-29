#!/usr/bin/env python
"""Copy the raw inputs out of the old `cell_image_registration` tree.

Only the small, irreplaceable files are copied: the rigidly aligned mask and
intensity stacks and the three landmark files per sequence.  Everything else
(pair datasets, FEM fields, model outputs) is derived and is rebuilt by the
`cellreg` commands.

    uv run python scripts/import_legacy_data.py --legacy ../cell_image_registration

Optionally also imports the trained checkpoints and the published result
tables, so the paper's figures can be rebuilt without retraining:

    uv run python scripts/import_legacy_data.py --legacy ... --with-checkpoints
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cellreg import paths  # noqa: E402
from cellreg.sequences import SEQUENCES  # noqa: E402

# Candidate checkpoints, identified by state-dict shape (see docs/legacy-map.md).
# The old tree records no link from a checkpoint to the numbers it produced, so
# these are *candidates*: evaluate them with `cellreg eval-landmarks` and read
# the answer off the results registry rather than trusting the file name.
CHECKPOINTS = {
    "fno_small": "FNO/exp_results/exp7/fno_epoch161.pth",
    "fno_large": "FNO/exp_results/exp1/fno_epoch81.pth",
    "fno_intensity_small": "FNO/exp_results_new_loss/exp3/fno_epoch201.pth",
    "fno_intensity_large": "FNO/exp_results_new_loss/exp5/best_fno_model_val.pth",
    "fno_intensity_channel": "FNO/exp_results_intensety/exp2/fno_epoch301.pth",
    "uno": "FNO/exp_results_UFNO/exp5/ufno_epoch301.pth",
    "uno_alt_exp7": "FNO/exp_results_UFNO/exp7/best_ufno_model_val.pth",
    "uno_alt_exp6": "FNO/exp_results_UFNO/exp6/best_ufno_model.pth",
}

LEGACY_TABLES = {
    "legacy_robustness_metrics.csv": "Base/global_result_df_2.csv",
    "legacy_alpha_fixed_k.csv": "Base/results/alpha/fixed_k/alpha_fixed_k_results.csv",
}


def copy(src: Path, dst: Path, dry: bool) -> bool:
    if not src.exists():
        print(f"  MISSING  {src}")
        return False
    print(f"  {'would copy' if dry else 'copy'}  {src.name}  ->  {dst}")
    if not dry:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legacy", type=Path, required=True, help="old project root")
    ap.add_argument("--with-checkpoints", action="store_true")
    ap.add_argument("--with-legacy-tables", action="store_true")
    ap.add_argument(
        "--with-perturbed",
        action="store_true",
        help="import the perturbed mask stacks used for the published figures",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    legacy = args.legacy.expanduser().resolve()
    if not (legacy / "Base" / "base_data").is_dir():
        ap.error(f"{legacy} does not look like the old project (no Base/base_data)")

    ok = True
    print(f"sequences -> {paths.SEQUENCES_RAW}")
    for seq in SEQUENCES:
        print(f"[{seq.sid}] {seq.source}")
        src_dir = legacy / "Base" / "base_data"
        spots_dir = legacy / "FNO" / "results to send" / seq.source
        ok &= copy(src_dir / f"{seq.source}_RA_body.tif", seq.mask_path, args.dry_run)
        ok &= copy(src_dir / f"{seq.source}_RA.tif", seq.image_path, args.dry_run)
        for kind in ("I", "B", "L"):
            ok &= copy(
                spots_dir / f"{seq.source}_spots{kind}.mat",
                seq.landmark_path(kind),
                args.dry_run,
            )

    if args.with_checkpoints:
        print(f"checkpoints -> {paths.RAW / 'checkpoints'}")
        for name, rel in CHECKPOINTS.items():
            copy(legacy / rel, paths.RAW / "checkpoints" / f"{name}.pth", args.dry_run)

    if args.with_perturbed:
        from cellreg.perturb import PERTURBATION_ORDER

        src_dir = legacy / "Base" / "datasets" / "deformation_dataset_base"
        print(f"perturbed masks -> {paths.RAW / 'perturbed'}")
        for seq in SEQUENCES:
            for name in PERTURBATION_ORDER:
                copy(
                    src_dir / f"{seq.source}_RA_body_{name}.tif",
                    paths.RAW / "perturbed" / seq.source / f"{name}.tif",
                    args.dry_run,
                )

    if args.with_legacy_tables:
        print(f"legacy tables -> {paths.RAW / 'legacy'}")
        for name, rel in LEGACY_TABLES.items():
            copy(legacy / rel, paths.RAW / "legacy" / name, args.dry_run)

    print("\ndone" if ok else "\ndone, with missing files (see MISSING above)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
