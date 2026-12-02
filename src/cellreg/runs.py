"""Experiment storage.

Every command that produces numbers writes them into a run directory:

    runs/<run_id>/
        config.yaml      fully resolved configuration, no defaults left implicit
        manifest.json    when, where, on what: git commit, host, device, versions
        metrics.jsonl    one JSON object per epoch or per evaluated unit
        summary.json     the headline numbers, written once at the end
        checkpoints/     model weights
        artifacts/       arrays, tables and figures belonging to this run

and appends a row to ``runs/index.csv``.  Nothing else writes to ``runs/``, so
a result can always be traced back to the configuration that produced it.  The
absence of exactly this link in the original project is why the provenance of
the published table could not be reconstructed.
"""

from __future__ import annotations

import json
import platform
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from . import paths

__all__ = ["Run", "list_runs", "load_run", "find_run"]

INDEX = "index.csv"
_INDEX_COLUMNS = ["run_id", "kind", "created", "status", "headline", "note"]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(paths.ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _package_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    # Read the installed metadata rather than importing: importing torch here
    # loads its libomp before gmsh's static one, which aborts FEM runs on macOS.
    from importlib.metadata import PackageNotFoundError, version

    for name, dist in (("numpy", "numpy"), ("scipy", "scipy"), ("torch", "torch"),
                       ("neuralop", "neuraloperator")):
        try:
            versions[name] = version(dist)
        except PackageNotFoundError:
            pass
    return versions


@dataclass
class Run:
    """A single reproducible unit of work."""

    run_id: str
    kind: str  # "train" | "eval" | "robustness" | "runtime" | ...
    config: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    _started: float = field(default=0.0, repr=False)

    # ---------------------------------------------------------------- paths
    @property
    def dir(self) -> Path:
        return paths.RUNS / self.run_id

    @property
    def checkpoints(self) -> Path:
        return self.dir / "checkpoints"

    @property
    def artifacts(self) -> Path:
        return self.dir / "artifacts"

    # ------------------------------------------------------------ lifecycle
    @classmethod
    def create(
        cls,
        kind: str,
        name: str | None = None,
        config: dict[str, Any] | None = None,
        note: str = "",
        overwrite: bool = False,
    ) -> Run:
        """Start a run.  Without ``name`` the id gets a UTC timestamp suffix."""
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        run_id = name or f"{kind}-{stamp}"
        run = cls(run_id=run_id, kind=kind, config=dict(config or {}), note=note)

        if run.dir.exists() and not overwrite and any(run.dir.iterdir()):
            raise FileExistsError(
                f"run {run_id!r} already exists at {run.dir}; "
                "pass --overwrite or choose another --name"
            )
        paths.ensure(run.dir, run.checkpoints, run.artifacts)
        run._started = time.time()

        (run.dir / "config.yaml").write_text(yaml.safe_dump(run.config, sort_keys=False))
        run._write_manifest(status="running")
        run._index(status="running", headline="")
        return run

    def _write_manifest(self, status: str, **extra: Any) -> None:
        manifest = {
            "run_id": self.run_id,
            "kind": self.kind,
            "status": status,
            "note": self.note,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - self._started, 3) if self._started else None,
            "git_commit": _git_commit(),
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "versions": _package_versions(),
            "paths": paths.describe(),
            **extra,
        }
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # -------------------------------------------------------------- logging
    def log(self, **record: Any) -> None:
        """Append one record to ``metrics.jsonl``."""
        with (self.dir / "metrics.jsonl").open("a") as fh:
            fh.write(json.dumps(record, default=float) + "\n")

    def save_summary(self, summary: dict[str, Any], headline: str = "") -> None:
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        self._write_manifest(status="done")
        self._index(status="done", headline=headline)

    def fail(self, error: str) -> None:
        self._write_manifest(status="failed", error=error)
        self._index(status="failed", headline=error[:80])

    def save_array(self, name: str, **arrays: Any) -> Path:
        import numpy as np

        path = self.artifacts / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        return path

    def save_table(self, name: str, frame) -> Path:
        path = self.artifacts / f"{name}.csv"
        frame.to_csv(path, index=False)
        return path

    # -------------------------------------------------------------- registry
    def _index(self, status: str, headline: str) -> None:
        import pandas as pd

        path = paths.RUNS / INDEX
        row = {
            "run_id": self.run_id,
            "kind": self.kind,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": status,
            "headline": headline,
            "note": self.note,
        }
        if path.exists():
            table = pd.read_csv(path)
            table = table[table["run_id"] != self.run_id]
            table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
        else:
            table = pd.DataFrame([row], columns=_INDEX_COLUMNS)
        table.to_csv(path, index=False)


def list_runs(kind: str | None = None):
    """The run registry as a DataFrame (empty if nothing has run yet)."""
    import pandas as pd

    path = paths.RUNS / INDEX
    if not path.exists():
        return pd.DataFrame(columns=_INDEX_COLUMNS)
    table = pd.read_csv(path)
    return table[table["kind"] == kind] if kind else table


def load_run(run_id: str) -> dict[str, Any]:
    """Config, manifest and summary of a finished run."""
    directory = paths.RUNS / run_id
    if not directory.is_dir():
        raise FileNotFoundError(f"no run {run_id!r} under {paths.RUNS}")

    def read_json(name: str) -> dict:
        path = directory / name
        return json.loads(path.read_text()) if path.exists() else {}

    config_path = directory / "config.yaml"
    return {
        "run_id": run_id,
        "dir": directory,
        "config": yaml.safe_load(config_path.read_text()) if config_path.exists() else {},
        "manifest": read_json("manifest.json"),
        "summary": read_json("summary.json"),
    }


def find_run(kind: str, **config_match: Any) -> str | None:
    """Most recent finished run of ``kind`` whose config matches every keyword."""
    table = list_runs(kind)
    for run_id in reversed(table.loc[table["status"] == "done", "run_id"].tolist()):
        config = load_run(run_id)["config"]
        if all(config.get(k) == v for k, v in config_match.items()):
            return run_id
    return None
