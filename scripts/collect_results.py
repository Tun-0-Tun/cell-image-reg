#!/usr/bin/env python
"""Bundle the run outputs into one archive to download from the server.

Includes everything needed to redo the analysis locally: the tables, the
summaries, the per-epoch metrics and the manifests that say how each number was
produced.  Excludes what is large and rebuildable: model checkpoints and the
derived dataset.

    uv run python scripts/collect_results.py
    uv run python scripts/collect_results.py --with-checkpoints   # adds ~1 GB

Writes ``cellreg-results-<host>-<date>.tar.gz`` next to the runs directory.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cellreg import paths  # noqa: E402

#: Per-run files worth carrying home.  Checkpoints are added only on request.
KEEP = ("config.yaml", "manifest.json", "summary.json", "metrics.jsonl", "split.json")
KEEP_DIRS = ("artifacts",)


def iter_members(with_checkpoints: bool):
    runs_root = paths.RUNS
    if not runs_root.is_dir():
        raise SystemExit(f"no runs directory at {runs_root}")

    index = runs_root / "index.csv"
    if index.exists():
        yield index, Path("runs/index.csv")

    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        if run_dir.name == "logs":
            continue
        for name in KEEP:
            path = run_dir / name
            if path.exists():
                yield path, Path("runs") / run_dir.name / name
        for name in KEEP_DIRS:
            directory = run_dir / name
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    yield path, Path("runs") / run_dir.name / path.relative_to(run_dir)
        if with_checkpoints:
            for path in sorted((run_dir / "checkpoints").glob("*.pth")):
                yield path, Path("runs") / run_dir.name / "checkpoints" / path.name

    logs = runs_root / "logs"
    if logs.is_dir():
        for path in sorted(logs.glob("*.log")):
            yield path, Path("runs/logs") / path.name

    results = paths.RESULTS
    if results.is_dir():
        for path in sorted(results.rglob("*")):
            if path.is_file():
                yield path, Path("results") / path.relative_to(results)


def summarise() -> dict:
    """A short index of what finished, so the archive explains itself."""
    from cellreg.runs import list_runs

    table = list_runs()
    return {
        "host": socket.gethostname(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runs": json.loads(table.to_json(orient="records")) if not table.empty else [],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-checkpoints", action="store_true", help="include model weights")
    ap.add_argument("--out", type=Path, help="archive path")
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    out = args.out or paths.RUNS.parent / f"cellreg-results-{socket.gethostname()}-{stamp}.tar.gz"

    members = list(iter_members(args.with_checkpoints))
    if not members:
        raise SystemExit("nothing to collect")

    manifest = paths.RUNS / "collection.json"
    manifest.write_text(json.dumps(summarise(), indent=2))

    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with tarfile.open(out, "w:gz") as tar:
        tar.add(manifest, arcname="runs/collection.json")
        for path, arcname in members:
            tar.add(path, arcname=str(arcname))
            total += path.stat().st_size

    print(f"{len(members) + 1} files, {total / 1e6:.1f} MB uncompressed")
    print(f"archive: {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    print("\ndownload it with, for example:")
    print(f"  scp {socket.gethostname()}:{out} .")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
