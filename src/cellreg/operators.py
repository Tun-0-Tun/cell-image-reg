"""Resolving "which operator" from the command line, once, for every command.

An operator is either the FEM reference or a trained model.  A model is named
either by a run id (preferred: the run records how it was trained) or by a
checkpoint path (for the legacy weights, whose training configuration is only
partly recoverable).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths, runs
from .fem.operator import FEMConfig
from .models import MODELS, get_spec

__all__ = ["Operator", "resolve_operator", "FEM"]

#: One-entry cache of the last FEM stack: the FEM-T sweep and plain FEM run on
#: the same masks back to back in every command, and only differ after the solve.
_last_fem: tuple[tuple, np.ndarray] | None = None


@dataclass
class Operator:
    """A named way of turning a mask sequence into displacement fields."""

    name: str  # short id used in tables and file names
    label: str  # human label used in figures
    kind: str  # "fem" or "model"
    model: str | None = None
    checkpoint: Path | None = None
    run_id: str | None = None
    #: how this model's inputs were rasterised during training; must match, or
    #: the model is evaluated on a different input distribution than it saw.
    raster_bounds: str = "fixed"
    #: >0: the model works on a canonical grid of this size (cellreg.inputs)
    canonical_grid: int = 0
    #: FEM-T(K): truncate the FEM field to K Fourier modes (kind "fem" only).
    modes: int | None = None
    #: FEM-S(M): keep harmonics 0..M of the Dirichlet datum (kind "fem" only).
    harmonics: int | None = None

    def fields(
        self,
        source: str,
        masks: np.ndarray | None = None,
        cfg: FEMConfig | None = None,
        device: str = "cpu",
        progress: bool = False,
    ) -> np.ndarray:
        import dataclasses

        from .inference import sequence_fields

        if cfg is not None and cfg.raster_bounds != self.raster_bounds:
            cfg = dataclasses.replace(cfg, raster_bounds=self.raster_bounds)

        if self.kind == "fem":
            return self._fem_fields(source, masks, cfg or FEMConfig(), progress)

        return sequence_fields(
            "fem" if self.kind == "fem" else self.model,
            source,
            masks=masks,
            checkpoint=None if self.kind == "fem" else str(self.checkpoint),
            model_name=self.model,
            cfg=cfg,
            device=device,
            progress=progress,
            grid=self.canonical_grid,
        )

    def _fem_fields(self, source, masks, cfg: FEMConfig, progress: bool) -> np.ndarray:
        global _last_fem
        import dataclasses
        import hashlib

        from . import sequences
        from .fem.operator import truncate_modes
        from .inference import fem_sequence_fields

        masks = sequences.load_masks(source) if masks is None else masks
        cfg = dataclasses.replace(cfg, boundary_harmonics=self.harmonics)
        key = (hashlib.sha1(np.ascontiguousarray(masks).tobytes()).hexdigest(), masks.shape,
               repr(cfg.to_dict()))
        if _last_fem is None or _last_fem[0] != key:
            _last_fem = (key, fem_sequence_fields(masks, cfg, progress=progress))
        fields = _last_fem[1]
        if self.modes is None:
            return fields
        return np.stack([truncate_modes(f, self.modes) for f in fields])

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "kind": self.kind,
            "model": self.model,
            "checkpoint": str(self.checkpoint) if self.checkpoint else None,
            "run_id": self.run_id,
            "raster_bounds": self.raster_bounds,
            "modes": self.modes,
            "harmonics": self.harmonics,
            "canonical_grid": self.canonical_grid,
        }


FEM = Operator(name="fem", label="FEM", kind="fem")


def resolve_operator(
    spec: str,
    checkpoint: str | None = None,
    run_id: str | None = None,
    raster_bounds: str = "fixed",
) -> Operator:
    """Turn a command-line operator spec into an :class:`Operator`.

    Accepted forms::

        fem                       the finite-element reference
        <model>                   with --checkpoint or --run
        <model>@<run_id>          weights from a run's best checkpoint
        <model>@<run_id>:<N>      weights saved after epoch N (train --save-epochs)
        <model>:<path.pth>        weights from an explicit file
        fem_trunc:<K>             FEM field truncated to K Fourier modes (FEM-T)
        fem_smooth:<M>            FEM on the datum low-passed to M harmonics (FEM-S)

    ``K`` or ``M`` may be ``inf``, which must reproduce plain FEM exactly.

    With neither suffix nor flag, falls back to
    ``data/raw/checkpoints/<model>.pth`` if it exists, which is where the
    imported legacy weights land.
    """
    if spec == "fem":
        return FEM
    for prefix, field, letter in (("fem_trunc:", "modes", "T"), ("fem_smooth:", "harmonics", "S")):
        if spec.startswith(prefix):
            value = spec[len(prefix):]
            n = None if value == "inf" else int(value)
            return Operator(name=spec, label=f"FEM-{letter}({'∞' if n is None else n})",
                            kind="fem", **{field: n})

    model = spec
    epoch: int | None = None
    canonical_grid = 0
    if "@" in spec:
        model, run_id = spec.split("@", 1)
        if ":" in run_id:
            run_id, epoch_text = run_id.split(":", 1)
            epoch = int(epoch_text)
    elif ":" in spec:
        model, checkpoint = spec.split(":", 1)

    if model not in MODELS:
        raise KeyError(f"unknown operator {model!r}; known: fem, {', '.join(sorted(MODELS))}")

    path: Path | None = None
    if run_id:
        record = runs.load_run(run_id)
        # The run knows how it was trained; that always wins over the flag.
        raster_bounds = record["config"].get("raster_bounds", raster_bounds)
        canonical_grid = record["config"].get("canonical_grid", 0)
        path = record["dir"] / "checkpoints" / "best.pth"
        if epoch is not None:
            path = record["dir"] / "checkpoints" / f"epoch_{epoch:03d}.pth"
        elif not path.exists():
            path = record["dir"] / "checkpoints" / "last.pth"
    elif checkpoint:
        path = Path(checkpoint)
    else:
        candidate = paths.RAW / "checkpoints" / f"{model}.pth"
        if candidate.exists():
            path = candidate

    if path is None or not path.exists():
        raise FileNotFoundError(
            f"no weights for {model!r}: pass --checkpoint PATH or --run RUN_ID "
            f"(looked for {paths.RAW / 'checkpoints' / f'{model}.pth'})"
        )

    name = f"{model}@{run_id}" if run_id else model
    label = get_spec(model).label
    if epoch is not None:
        name, label = f"{name}:{epoch}", f"{label} (epoch {epoch})"
    if canonical_grid:
        label = f"{label}, {canonical_grid}² grid"
    return Operator(
        name=name,
        label=label,
        kind="model",
        model=model,
        checkpoint=path,
        run_id=run_id,
        raster_bounds=raster_bounds,
        canonical_grid=canonical_grid,
    )
