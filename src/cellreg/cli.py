"""Command line interface.

Every command that produces numbers creates a run under ``runs/`` and writes
its tables there; ``--name`` gives the run a stable id so it can be referred to
later.  Run ``cellreg <command> --help`` for the options of one command.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import paths

__all__ = ["main", "build_parser"]


def _limit_threads() -> None:
    """Honour OMP_NUM_THREADS inside torch as well as in BLAS.

    The server driver pins the job to one core; torch keeps its own thread pool
    that ignores the environment unless told, which would otherwise saturate the
    machine during the CPU-bound FEM and evaluation steps.
    """
    import os

    threads = os.environ.get("OMP_NUM_THREADS")
    if not threads:
        return
    try:
        import torch

        torch.set_num_threads(int(threads))
        torch.set_num_interop_threads(1)
    except (ImportError, RuntimeError, ValueError):
        pass


# --------------------------------------------------------------------------
# shared argument groups
# --------------------------------------------------------------------------
def _add_fem_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("FEM")
    group.add_argument("--n-points", type=int, default=100, help="contour samples (default: 100)")
    group.add_argument("--poisson", type=float, default=0.4, help="Poisson ratio (default: 0.4)")
    group.add_argument("--young", type=float, default=100_000.0, help="Young modulus (cancels)")
    group.add_argument("--mesh-size", type=float, default=1000.0, help="gmsh target element size")
    group.add_argument(
        "--fem-solver",
        default="sparse_direct",
        choices=["sparse_direct", "dense_saddle"],
        help="sparse_direct is the default; dense_saddle reproduces the original",
    )
    group.add_argument(
        "--extension",
        default="none",
        choices=["none", "elastic"],
        help="field outside the nucleus: 'none' jumps to 0 at the contour (the published "
        "targets), 'elastic' continues the elastic solution to 0 on the frame edge",
    )
    group.add_argument(
        "--raster-bounds",
        default="fixed",
        choices=["fixed", "legacy"],
        help="bounds check when rasterising the boundary datum; 'legacy' reproduces "
        "the original swapped check, which drops a quarter of B1's samples. Use it "
        "only to evaluate the imported legacy checkpoints.",
    )


def _fem_config(args):
    from .fem.operator import FEMConfig

    return FEMConfig(
        n_points=args.n_points,
        young=args.young,
        poisson=args.poisson,
        mesh_size=args.mesh_size,
        solver=args.fem_solver,
        raster_bounds=args.raster_bounds,
        extension=getattr(args, "extension", "none"),
    )


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("run")
    group.add_argument("--name", help="stable run id (default: kind + timestamp)")
    group.add_argument("--note", default="", help="free-text note stored in the manifest")
    group.add_argument("--overwrite", action="store_true", help="reuse an existing run directory")


def _sequences_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sequences",
        nargs="*",
        default=["all"],
        metavar="SEQ",
        help="B1..B4 or Series names; default all",
    )


def _operators_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--operators",
        nargs="+",
        default=["fem"],
        metavar="OP",
        help="fem, or a model name; use model@run_id or model:path.pth to pick weights",
    )
    parser.add_argument("--checkpoint", help="weights for a single model operator")
    parser.add_argument("--run", dest="run_id", help="take weights from this training run")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")


def _masks_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--masks",
        default="stored",
        choices=["stored", "generated", "stored_only"],
        help=(
            "where perturbed masks come from: 'stored' uses the imported original "
            "stacks and falls back to regenerating, 'generated' always regenerates, "
            "'stored_only' fails if a stack is missing"
        ),
    )


def _resolve_operators(args):
    from .operators import resolve_operator

    bounds = getattr(args, "raster_bounds", "fixed")
    return [
        resolve_operator(spec, args.checkpoint, args.run_id, bounds) for spec in args.operators
    ]


def _resolve_device(name: str) -> str:
    if name != "auto":
        return name
    try:
        from .training import resolve_device

        return resolve_device("auto")
    except ImportError:
        return "cpu"


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def cmd_info(args) -> int:
    from . import sequences

    print("paths")
    for key, value in paths.describe().items():
        print(f"  {key:8s} {value}")

    print("\nsequences")
    for seq in sequences.SEQUENCES:
        if not seq.exists():
            print(f"  {seq.sid}  {seq.source:16s}  MISSING (run scripts/import_legacy_data.py)")
            continue
        frames = sequences.frame_count(seq.source)
        height, width = sequences.frame_shape(seq.source)
        n_pairs = frames * (frames - 1) // 2
        built = (paths.PAIRS / seq.source / "meta.json").exists()
        print(
            f"  {seq.sid}  {seq.source:16s}  {frames:3d} frames  {height}x{width}"
            f"  {n_pairs:4d} pairs  built={'yes' if built else 'no'}"
        )

    total = sum(
        sequences.frame_count(s.source) * (sequences.frame_count(s.source) - 1) // 2
        for s in sequences.SEQUENCES
        if s.exists()
    )
    print(f"  total pairs over all sequences: {total}")

    print("\ncheckpoints")
    ckpt_dir = paths.RAW / "checkpoints"
    found = sorted(ckpt_dir.glob("*.pth")) if ckpt_dir.is_dir() else []
    for path in found:
        print(f"  {path.stem:24s} {path.stat().st_size / 1e6:7.1f} MB")
    if not found:
        print("  none (import them or train)")

    print("\nenvironment")
    try:
        import torch

        device = _resolve_device("auto")
        print(f"  torch {torch.__version__}, device would be {device}")
    except ImportError:
        print("  torch not installed (install the [nn] extra to train or run models)")
    return 0


def cmd_check_data(args) -> int:
    """Verify the raw inputs before a long run starts.

    A missing perturbed stack does not fail loudly by itself -- `--masks stored`
    quietly regenerates one, and a regenerated T3 is a much milder perturbation
    than the stored original.  Catching it here costs two seconds; catching it
    afterwards costs the run.
    """
    import hashlib

    from . import sequences
    from .perturb import PERTURBATION_ORDER

    missing: list[str] = []

    print("sequences")
    for seq in sequences.SEQUENCES:
        parts = {"mask": seq.mask_path, "image": seq.image_path}
        parts |= {f"spots{k}": seq.landmark_path(k) for k in ("I", "B", "L")}
        absent = [n for n, p in parts.items() if not p.exists()]
        if absent:
            missing += [f"{seq.source}/{n}" for n in absent]
            print(f"  {seq.sid}  {seq.source:16s}  MISSING: {', '.join(absent)}")
            continue
        frames = sequences.frame_count(seq.source)
        height, width = sequences.frame_shape(seq.source)
        print(f"  {seq.sid}  {seq.source:16s}  {frames:3d} frames  {height}x{width}  ok")

    print("\nperturbed masks")
    for seq in sequences.SEQUENCES:
        directory = paths.RAW / "perturbed" / seq.source
        absent = [n for n in PERTURBATION_ORDER if not (directory / f"{n}.tif").exists()]
        if absent:
            missing += [f"perturbed/{seq.source}/{n}" for n in absent]
            print(f"  {seq.sid}  missing {len(absent)}/{len(PERTURBATION_ORDER)}: {absent[0]} ...")
        else:
            print(f"  {seq.sid}  {len(PERTURBATION_ORDER)}/{len(PERTURBATION_ORDER)}  ok")

    manifest = paths.RAW / "MANIFEST.sha256"
    if args.verify_hashes and manifest.exists():
        print("\nchecksums")
        bad = 0
        for line in manifest.read_text().splitlines():
            digest, _, name = line.partition("  ")
            path = paths.ROOT / name
            if not path.exists():
                continue
            h = hashlib.sha256()
            with path.open("rb") as fh:
                while block := fh.read(1 << 20):
                    h.update(block)
            if h.hexdigest() != digest:
                bad += 1
                print(f"  CORRUPT {name}")
        print(f"  {'all files match' if bad == 0 else f'{bad} file(s) differ'}")
        if bad:
            missing.append(f"{bad} corrupt file(s)")
    elif args.verify_hashes:
        print(f"\nno {manifest.name}; pack the data with scripts/pack_data.py to get one")

    if missing:
        print(f"\n{len(missing)} item(s) missing or corrupt -- see docs/server-run.md")
        return 1
    print("\nraw data complete")
    return 0


def cmd_build_pairs(args) -> int:
    from . import sequences
    from .data.pairs import build_sequence
    from .runs import Run

    cfg = _fem_config(args)
    seqs = sequences.resolve(args.sequences)
    run = Run.create(
        "build-pairs",
        name=args.name,
        note=args.note,
        overwrite=args.overwrite,
        config={
            "sequences": [s.source for s in seqs],
            "fem": cfg.to_dict(),
            "stride": args.stride,
            "max_pairs": args.max_pairs,
            "dtype": args.dtype,
            "pairs_root": args.pairs_root,
        },
    )
    try:
        summary = {}
        for seq in seqs:
            out = build_sequence(
                seq.source,
                cfg=cfg,
                stride=args.stride,
                max_pairs=args.max_pairs,
                dtype=args.dtype,
                root=Path(args.pairs_root) if args.pairs_root else None,
                progress=not args.quiet,
            )
            meta = json.loads((out / "meta.json").read_text())
            summary[seq.source] = {
                "n_pairs": meta["n_pairs"],
                "mesh_nodes_mean": meta["mesh"]["nodes_mean"],
                "path": str(out),
            }
            print(f"{seq.sid} {seq.source}: {meta['n_pairs']} pairs -> {out}")
        run.save_summary(summary, headline=f"{sum(v['n_pairs'] for v in summary.values())} pairs")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_train(args) -> int:
    from .data.pairs import load_pairs
    from .data.splits import make_split
    from .runs import Run
    from .training import TrainConfig, train

    cfg = TrainConfig(
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer=args.optimizer,
        weight_decay=args.weight_decay,
        scheduler=args.scheduler,
        gamma=args.gamma,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        early_stopping_patience=args.patience,
        max_batches_per_epoch=args.max_batches_per_epoch,
        raster_bounds=args.raster_bounds,
        split_scheme=args.split,
        split_seed=args.split_seed,
        held_out=args.held_out,
        pairs_root=args.pairs_root,
        sequences=list(args.sequences),
        save_epochs=list(args.save_epochs),
        canonical_grid=args.canonical_grid,
    )

    stores = load_pairs(args.sequences, Path(args.pairs_root) if args.pairs_root else None)
    split = make_split(stores, cfg.split_scheme, cfg.split_seed, held_out=cfg.held_out)
    print(f"split {cfg.split_scheme}: {split.counts()}")

    run = Run.create(
        "train", name=args.name, note=args.note, overwrite=args.overwrite, config=cfg.to_dict()
    )
    try:
        summary = train(cfg, stores, split, run)
        run.save_summary(
            summary, headline=f"{cfg.model} val={summary['best_val_loss']:.5g}"
        )
        print(json.dumps(summary, indent=2, default=str))
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_eval_landmarks(args) -> int:
    from .eval_accuracy import accuracy_table, evaluate_operators
    from .runs import Run

    operators = _resolve_operators(args)
    cfg = _fem_config(args)
    device = _resolve_device(args.device)

    run = Run.create(
        "eval",
        name=args.name,
        note=args.note,
        overwrite=args.overwrite,
        config={
            "operators": [o.to_dict() for o in operators],
            "sequences": list(args.sequences),
            "fem": cfg.to_dict(),
            "device": device,
        },
    )
    try:
        curves = evaluate_operators(
            operators, args.sequences, cfg=cfg, device=device, run=run, progress=not args.quiet
        )
        run.save_table("error_curves", curves)
        table = accuracy_table(curves)
        run.save_table("accuracy_table", table)

        print()
        print(table.to_string(index=False, float_format=lambda v: f"{v:6.2f}"))
        # `table` has MultiIndex columns, so select the two by their full key.
        headline = ", ".join(
            f"{name}={value:.2f}"
            for name, value in zip(
                table[("operator", "")], table[("mean", "all")], strict=True
            )
        )
        run.save_summary({"table": json.loads(table.to_json(orient="records"))}, headline=headline)
        print(f"\nwritten to {run.dir}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_stats(args) -> int:
    import pandas as pd

    from .eval_accuracy import significance_table
    from .runs import Run, load_run

    source = Path(args.curves) if args.curves else load_run(args.from_run)["dir"] / "artifacts" / "error_curves.csv"
    curves = pd.read_csv(source)

    run = Run.create(
        "stats",
        name=args.name,
        note=args.note,
        overwrite=args.overwrite,
        config={
            "curves": str(source),
            "reference": args.reference,
            "seed": args.seed,
            "cluster": args.cluster,
            "kinds": args.kinds,
        },
    )
    try:
        table = significance_table(
            curves,
            args.reference,
            args.against,
            seed=args.seed,
            cluster=None if args.cluster == "none" else args.cluster,
            kinds=args.kinds,
        )
        run.save_table("significance", table)
        print(table.to_string(index=False))
        run.save_summary({"comparisons": json.loads(table.to_json(orient="records"))})
        print(f"\nwritten to {run.dir}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_severity(args) -> int:
    from .eval_robustness import severity_table
    from .runs import Run

    run = Run.create(
        "severity",
        name=args.name,
        note=args.note,
        overwrite=args.overwrite,
        config={
            "sequences": list(args.sequences),
            "k_values": args.k,
            "n_points": args.n_points,
            "masks": args.masks,
            "matching": args.matching,
        },
    )
    try:
        table = severity_table(
            args.sequences,
            args.perturbations,
            k_values=tuple(args.k),
            n_points=args.n_points,
            prefer=args.masks,
            matching=args.matching,
            delta_pairs=args.delta_pairs,
            progress=not args.quiet,
        )
        run.save_table("severity", table)
        columns = [c for c in ("c", "c_prime", "delta") if c in table]
        summary = table.groupby(["label", "family"], as_index=False)[columns].mean()
        print(summary.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
        run.save_summary({"severity": json.loads(summary.to_json(orient="records"))})
        print(f"\nwritten to {run.dir}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_robustness(args) -> int:
    from .eval_robustness import operator_difference, robustness_table
    from .runs import Run

    operators = _resolve_operators(args)
    cfg = _fem_config(args)
    device = _resolve_device(args.device)

    run = Run.create(
        "robustness",
        name=args.name,
        note=args.note,
        overwrite=args.overwrite,
        config={
            "operators": [o.to_dict() for o in operators],
            "sequences": list(args.sequences),
            "perturbations": args.perturbations,
            "region": args.region,
            "masks": args.masks,
            "fem": cfg.to_dict(),
            "device": device,
        },
    )
    try:
        table = robustness_table(
            operators,
            args.sequences,
            args.perturbations,
            cfg=cfg,
            device=device,
            region=args.region,
            prefer=args.masks,
            run=run,
            progress=not args.quiet,
        )
        run.save_table("robustness", table)

        per_operator = table.groupby(["label", "perturbation_label"], as_index=False)[
            ["mse", "epe", "jde"]
        ].mean()
        run.save_table("robustness_per_operator", per_operator)
        print(per_operator.to_string(index=False, float_format=lambda v: f"{v:9.5f}"))

        summary = {"per_operator": json.loads(per_operator.to_json(orient="records"))}
        names = table["operator"].unique().tolist()
        if args.reference in names and len(names) > 1:
            other = args.compare or next(n for n in names if n != args.reference)
            difference = operator_difference(table, args.reference, other)
            run.save_table("robustness_difference", difference)
            summary["difference"] = json.loads(difference.to_json(orient="records"))
            print(f"\n{args.reference} minus {other}:")
            print(difference.to_string(index=False, float_format=lambda v: f"{v:9.5f}"))
        run.save_summary(summary)
        print(f"\nwritten to {run.dir}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_depth_profile(args) -> int:
    from .eval_robustness import depth_profile
    from .runs import Run

    operators = _resolve_operators(args)
    cfg = _fem_config(args)
    device = _resolve_device(args.device)

    run = Run.create(
        "depth-profile",
        name=args.name,
        note=args.note,
        overwrite=args.overwrite,
        config={
            "operators": [o.to_dict() for o in operators],
            "sequences": list(args.sequences),
            "perturbations": args.perturbations,
            "masks": args.masks,
            "fem": cfg.to_dict(),
            "device": device,
        },
    )
    try:
        table = depth_profile(
            operators,
            args.sequences,
            args.perturbations,
            cfg=cfg,
            device=device,
            prefer=args.masks,
            progress=not args.quiet,
        )
        run.save_table("depth_profile", table)
        summary = table.pivot_table(
            index=["perturbation_label", "depth_min"], columns="label", values="deviation"
        )
        print(summary.to_string(float_format=lambda v: f"{v:9.4f}"))
        run.save_summary({"profile": json.loads(table.to_json(orient="records"))})
        print(f"\nwritten to {run.dir}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_runtime(args) -> int:
    from .eval_runtime import benchmark
    from .runs import Run

    operators = _resolve_operators(args)
    cfg = _fem_config(args)
    device = _resolve_device(args.device)

    run = Run.create(
        "runtime",
        name=args.name,
        note=args.note,
        overwrite=args.overwrite,
        config={
            "operators": [o.to_dict() for o in operators],
            "source": args.source,
            "n_pairs": args.n_pairs,
            "repeats": args.repeats,
            "device": device,
            "fem": cfg.to_dict(),
        },
    )
    try:
        table = benchmark(
            operators,
            source=args.source,
            n_pairs=args.n_pairs,
            repeats=args.repeats,
            cfg=cfg,
            device=device,
            batch_size=args.batch_size,
        )
        run.save_table("runtime", table)
        print(table.to_string(index=False, float_format=lambda v: f"{v:9.2f}"))
        run.save_summary({"runtime": json.loads(table.to_json(orient="records"))})
        print(f"\nwritten to {run.dir}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_boundary_spectrum(args) -> int:
    import pandas as pd

    from .data.pairs import load_pairs
    from .data.splits import Split
    from .eval_spectrum import band_summary, boundary_spectrum
    from .runs import Run, load_run

    operators = _resolve_operators(args)
    device = _resolve_device(args.device)
    split = Split.from_json((load_run(args.split_run)["dir"] / "split.json").read_text())
    stores = load_pairs(list(split.parts[args.part]), Path(args.pairs_root) if args.pairs_root else None)

    run = Run.create(
        "spectrum",
        name=args.name,
        note=args.note,
        overwrite=args.overwrite,
        config={
            "operators": [o.to_dict() for o in operators],
            "split_run": args.split_run,
            "part": args.part,
            "cut": args.cut,
            "depth": args.depth,
            "device": device,
        },
    )
    try:
        spectra, pairs = [], []
        for operator in operators:
            spectrum, per_pair = boundary_spectrum(
                operator, stores, split, args.part, device=device, cut=args.cut, depth=args.depth
            )
            spectra.append(spectrum)
            pairs.append(per_pair)
            if not args.quiet:
                print(f"  {operator.name}: {len(per_pair)} pairs")
        pairs = pd.concat(pairs, ignore_index=True)
        summary = band_summary(pairs)
        run.save_table("spectrum", pd.concat(spectra, ignore_index=True))
        run.save_table("pairs", pairs)
        run.save_table("bands", summary)
        print(summary.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
        run.save_summary({"bands": json.loads(summary.to_json(orient="records"))})
        print(f"\nwritten to {run.dir}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_calibrate_synthetic(args) -> int:
    import pandas as pd

    from .runs import Run
    from .synthetic import SynthConfig, calibrate, real_power

    run = Run.create("synth-calibration", name=args.name, note=args.note, overwrite=args.overwrite,
                     config={"n_pairs": args.n_pairs, "iterations": args.iterations, "seed": args.seed})
    try:
        real = real_power()
        cfg, history = calibrate(SynthConfig(), real[1], args.n_pairs, args.iterations, args.seed)
        table = pd.DataFrame({
            "m": range(real.shape[1]), "real_xy": real[0], "real_normal": real[1],
            "synthetic_xy": history[-1][0], "synthetic_normal": history[-1][1],
            **{f"synthetic_normal_{i}": h[1] for i, h in enumerate(history[:-2])},
        })
        run.save_table("spectrum", table)
        (run.artifacts / "generator.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        last, target = history[-1][0], real[0]
        headline = (f"x/y spectrum: low {last[1:9].sum() / target[1:9].sum():.2f}, "
                    f"high {last[9:].sum() / target[9:].sum():.2f} of real")
        run.save_summary({"generator": cfg.to_dict()}, headline=headline)
        print(f"{headline}\nwritten to {run.dir}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_build_synthetic(args) -> int:
    from .runs import Run, load_run
    from .synthetic import SynthConfig, build

    generator = json.loads((load_run(args.calibration)["dir"] / "artifacts" / "generator.json").read_text())
    cfg = SynthConfig(**{k: (tuple(v) if k in ("radius", "radius_frac", "aspect") else v)
                         for k, v in generator.items()})
    cfg.frame_shapes = [tuple(s) for s in cfg.frame_shapes]
    root = Path(args.pairs_root)
    run = Run.create("build-synthetic", name=args.name, note=args.note, overwrite=args.overwrite,
                     config={"calibration": args.calibration, "n_pairs": args.n_pairs,
                             "pairs_root": str(root), "seed": args.seed, "dtype": args.dtype,
                             "fem": _fem_config(args).to_dict(), "generator": cfg.to_dict()})
    try:
        counts = build(cfg, args.n_pairs, root, seed=args.seed, dtype=args.dtype,
                       fem=_fem_config(args), progress=not args.quiet)
        run.save_summary({"stores": counts}, headline=f"{sum(counts.values())} synthetic pairs")
        print(f"{counts}\nwritten to {root}")
    except Exception as error:
        run.fail(f"{type(error).__name__}: {error}")
        raise
    return 0


def cmd_figures(args) -> int:
    from .figures.build import build_figures

    written = build_figures(
        which=args.which,
        out_dir=Path(args.out) if args.out else paths.RESULTS / "figures",
        eval_run=args.eval_run,
        robustness_run=args.robustness_run,
        severity_run=args.severity_run,
        pixel_size_um=args.pixel_size_um,
    )
    for path in written:
        print(path)
    return 0 if written else 1


def cmd_runs(args) -> int:
    from .runs import list_runs, load_run

    if args.show:
        record = load_run(args.show)
        print(json.dumps({k: v for k, v in record.items() if k != "dir"}, indent=2, default=str))
        print(f"\ndirectory: {record['dir']}")
        return 0

    table = list_runs(args.kind)
    if table.empty:
        print(f"no runs recorded under {paths.RUNS}")
        return 0

    # Keep the listing narrow enough to read in a terminal.
    table = table.copy()
    table["created"] = table["created"].str.replace("T", " ").str[:16]
    for column in ("headline", "note"):
        table[column] = table[column].fillna("").astype(str).str.slice(0, 60)
    print(table.to_string(index=False, justify="left"))
    return 0


def cmd_identify(args) -> int:
    from .models import MODELS, identify_checkpoint

    for path in args.checkpoints:
        matches = identify_checkpoint(path)
        if not matches:
            print(f"{path}: no known architecture matches")
            continue
        detail = ", ".join(f"{m} ({MODELS[m].label})" for m in matches)
        print(f"{path}: {detail}")
        if len(matches) > 1:
            print("  ambiguous: these variants share an architecture and differ only in training")
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cellreg", description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="suppress per-item progress")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="paths, data status and environment")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("check-data", help="verify the raw inputs before a long run")
    p.add_argument(
        "--verify-hashes",
        action="store_true",
        help="also check the files against data/raw/MANIFEST.sha256",
    )
    p.set_defaults(func=cmd_check_data)

    p = sub.add_parser("build-pairs", help="solve the FEM problem for every training pair")
    _sequences_arg(p)
    _add_fem_args(p)
    _add_run_args(p)
    p.add_argument("--stride", type=int, default=1, help="keep every Nth frame (laptop profile)")
    p.add_argument("--max-pairs", type=int, help="cap the pairs per sequence")
    p.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    p.add_argument("--pairs-root", help="write the pairs here instead of data/derived/pairs")
    p.set_defaults(func=cmd_build_pairs)

    p = sub.add_parser("train", help="train one learned operator")
    _sequences_arg(p)
    _add_run_args(p)
    p.add_argument("--model", default="uno", help="model name (see cellreg identify)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", default="adam", choices=["adam", "adamw", "sgd"])
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--scheduler", default="none", choices=["none", "cosine", "plateau"])
    p.add_argument("--gamma", type=float, help="intensity-term weight; default from the model spec")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--patience", type=int, default=0, help="early stopping; 0 disables")
    p.add_argument("--max-batches-per-epoch", type=int, default=0, help="shorten epochs for smoke runs")
    p.add_argument(
        "--raster-bounds", default="fixed", choices=["fixed", "legacy"],
        help="'fixed' corrects the original swapped bounds check; use 'legacy' only to "
        "reproduce the released checkpoints",
    )
    p.add_argument("--split", default="random", choices=["random", "frame_disjoint", "loso"])
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--held-out", help="sequence to hold out (required for --split loso)")
    p.add_argument("--pairs-root", help="read the pairs from here instead of data/derived/pairs")
    p.add_argument("--save-epochs", nargs="*", type=int, default=[], metavar="N",
                   help="also keep the weights after these epochs (1-based)")
    p.add_argument("--canonical-grid", type=int, default=0, metavar="N",
                   help="train on an N x N canonical grid around the nucleus (0 = the frame)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval-landmarks", help="registration error on the annotated landmarks")
    _sequences_arg(p)
    _operators_arg(p)
    _add_fem_args(p)
    _add_run_args(p)
    p.set_defaults(func=cmd_eval_landmarks)

    p = sub.add_parser("stats", help="paired tests over the per-frame errors")
    _add_run_args(p)
    p.add_argument("--from-run", help="eval run to read error_curves.csv from")
    p.add_argument("--curves", help="path to an error_curves.csv")
    p.add_argument("--reference", default="uno", help="operator on the left of each comparison")
    p.add_argument("--against", nargs="*", help="operators to compare it with (default: all others)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--cluster",
        default="sid",
        choices=["sid", "none"],
        help="independent unit for the test; 'sid' (default) treats a sequence as one, "
        "'none' treats every frame as independent and overstates significance",
    )
    p.add_argument(
        "--kinds",
        nargs="*",
        choices=["I", "B", "L"],
        help="restrict to some point categories; they move in opposite directions",
    )
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("severity", help="c, c' and alpha for every perturbation family")
    _sequences_arg(p)
    _add_run_args(p)
    p.add_argument("--perturbations", nargs="*")
    p.add_argument("--k", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    p.add_argument("--n-points", type=int, default=100)
    p.add_argument(
        "--matching",
        default="index",
        choices=["index", "nearest"],
        help="'index' follows the paper's definition; 'nearest' reproduces the original script",
    )
    p.add_argument(
        "--delta-pairs",
        type=int,
        default=8,
        help="frame pairs used to measure the change of the Dirichlet datum; 0 skips it",
    )
    _masks_arg(p)
    p.set_defaults(func=cmd_severity)

    p = sub.add_parser("robustness", help="operator response to mask perturbations")
    _sequences_arg(p)
    _operators_arg(p)
    _add_fem_args(p)
    _add_run_args(p)
    p.add_argument("--perturbations", nargs="*")
    p.add_argument(
        "--region",
        default="frame",
        choices=["frame", "clean_mask", "intersection"],
        help="where the field metrics are averaged; 'frame' reproduces the published "
        "numbers, 'intersection' is the well-posed comparison",
    )
    p.add_argument("--reference", default="fem", help="operator subtracted from")
    p.add_argument("--compare", help="operator subtracted")
    _masks_arg(p)
    p.set_defaults(func=cmd_robustness)

    p = sub.add_parser(
        "depth-profile", help="how far into the nucleus a contour perturbation propagates"
    )
    _sequences_arg(p)
    _operators_arg(p)
    _add_fem_args(p)
    _add_run_args(p)
    p.add_argument("--perturbations", nargs="*")
    _masks_arg(p)
    p.set_defaults(func=cmd_depth_profile)

    p = sub.add_parser("runtime", help="cost of one registration")
    _operators_arg(p)
    _add_fem_args(p)
    _add_run_args(p)
    p.add_argument("--source", default="Series015")
    p.add_argument("--n-pairs", type=int, default=10)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.set_defaults(func=cmd_runtime)

    p = sub.add_parser(
        "boundary-spectrum", help="harmonics of the predicted field along the contour vs the datum"
    )
    _operators_arg(p)
    _add_run_args(p)
    p.add_argument("--split-run", required=True, help="training run whose split.json picks the pairs")
    p.add_argument("--part", default="test", choices=["train", "val", "test"])
    p.add_argument("--cut", type=int, default=8, help="last harmonic of the low band (default: 8)")
    p.add_argument("--depth", type=int, default=3,
                   help="read the fields this many px inside the contour (default: 3)")
    p.add_argument("--pairs-root", help="read the pairs from here instead of data/derived/pairs")
    p.set_defaults(func=cmd_boundary_spectrum)

    p = sub.add_parser("calibrate-synthetic",
                       help="match the synthetic datum spectrum to neighbouring real frames")
    _add_run_args(p)
    p.add_argument("--n-pairs", type=int, default=300, help="synthetic pairs per iteration")
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_calibrate_synthetic)

    p = sub.add_parser("build-synthetic", help="generate synthetic pairs and their FEM targets")
    _add_fem_args(p)
    _add_run_args(p)
    p.add_argument("--calibration", required=True, help="calibrate-synthetic run to take the generator from")
    p.add_argument("--n-pairs", type=int, default=25000)
    p.add_argument("--pairs-root", required=True, help="where to write the stores")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dtype", default="float16", choices=["float32", "float16"])
    p.set_defaults(func=cmd_build_synthetic)

    p = sub.add_parser("figures", help="rebuild the manuscript figures from stored tables")
    p.add_argument("which", nargs="*", default=["all"], help="figure names, or 'all'")
    p.add_argument("--out", help="output directory (default: results/figures)")
    p.add_argument("--eval-run", help="run id holding error_curves.csv")
    p.add_argument("--robustness-run", help="run id holding robustness tables")
    p.add_argument("--severity-run", help="run id holding severity.csv")
    p.add_argument("--pixel-size-um", type=float, help="adds a scale bar to the landmark figure")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("runs", help="list or inspect recorded runs")
    p.add_argument("--kind", help="filter by kind")
    p.add_argument("--show", metavar="RUN_ID", help="print one run's config and summary")
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("identify", help="infer which architecture a checkpoint belongs to")
    p.add_argument("checkpoints", nargs="+")
    p.set_defaults(func=cmd_identify)

    return parser


def main(argv: list[str] | None = None) -> int:
    _limit_threads()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "quiet"):
        args.quiet = False
    try:
        return args.func(args)
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
