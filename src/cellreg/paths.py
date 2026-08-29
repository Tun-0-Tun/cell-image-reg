"""Project path resolution.

Every path in the project is derived from three roots so that the same code
runs unchanged on a laptop and on a GPU server:

    CELLREG_ROOT     repository root            (default: this file's grandparent)
    CELLREG_DATA     raw + derived data         (default: $CELLREG_ROOT/data)
    CELLREG_RUNS     training / eval outputs    (default: $CELLREG_ROOT/runs)

On the server, point CELLREG_DATA and CELLREG_RUNS at scratch storage and keep
the checkout read-only.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


ROOT: Path = _env_path("CELLREG_ROOT", Path(__file__).resolve().parents[2])
DATA: Path = _env_path("CELLREG_DATA", ROOT / "data")
RUNS: Path = _env_path("CELLREG_RUNS", ROOT / "runs")

CONFIGS: Path = ROOT / "configs"
RESULTS: Path = ROOT / "results"

RAW: Path = DATA / "raw"
DERIVED: Path = DATA / "derived"

#: Per-sequence source files, as written by ``scripts/import_legacy_data.py``.
SEQUENCES_RAW: Path = RAW / "sequences"

#: Boundary data + FEM reference fields for every training pair.
PAIRS: Path = DERIVED / "pairs"

#: Dense displacement fields for consecutive frames of a whole sequence,
#: one directory per operator (``fem`` or a run id).
SEQ_FIELDS: Path = DERIVED / "seq_fields"

#: Perturbed mask stacks, one directory per perturbation label.
PERTURBED: Path = DERIVED / "perturbed"


def ensure(*paths: Path) -> None:
    """Create every given directory (and parents)."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def describe() -> dict[str, str]:
    """Resolved roots, for logging and run manifests."""
    return {
        "root": str(ROOT),
        "data": str(DATA),
        "runs": str(RUNS),
        "results": str(RESULTS),
    }
