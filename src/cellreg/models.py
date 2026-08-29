"""The learned solution operators, and how to recover one from a checkpoint.

Five model variants appear in the paper.  Their architectures are defined once,
here, and referred to everywhere else by name.  ``identify_checkpoint`` reads a
bare ``state_dict`` and reports which variant it is, which is how the
provenance of the original, undocumented checkpoints was recovered.

Requires the ``nn`` extra (torch + neuraloperator 0.2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ModelSpec", "MODELS", "build_model", "count_parameters", "identify_checkpoint"]


@dataclass(frozen=True)
class ModelSpec:
    """One row of the paper's architecture table."""

    name: str
    label: str  # as printed in the paper
    arch: str  # "FNO" or "UNO"
    kwargs: dict[str, Any] = field(default_factory=dict)
    gamma: float = 0.0  # weight of the intensity term; 0 = operator loss only
    n_params: int | None = None  # filled in by build_model / count_parameters

    @property
    def in_channels(self) -> int:
        return int(self.kwargs["in_channels"])

    @property
    def uses_intensity(self) -> bool:
        return self.gamma > 0


def _fno(**kw: Any) -> dict[str, Any]:
    return dict(out_channels=2, **kw)


#: Architectures recovered from the original training scripts and confirmed
#: against the released checkpoints by :func:`identify_checkpoint`.
#:
#: ``fno_small`` and ``fno_intensity_small`` are the *same* architecture and
#: differ only in ``gamma``, so a bare checkpoint cannot tell them apart.
#: ``fno_intensity_channel`` is a third intensity-aware variant that feeds the
#: image as an extra input channel instead of adding a loss term; it is the
#: family in the old ``exp_results_intensety`` directory and the paper does not
#: describe it.  See docs/paper-todo-answers.md.
MODELS: dict[str, ModelSpec] = {
    "fno_small": ModelSpec(
        name="fno_small",
        label="FNO (small)",
        arch="FNO",
        kwargs=_fno(in_channels=2, n_modes=(16, 16), hidden_channels=32, n_layers=6),
        gamma=0.0,
    ),
    "fno_large": ModelSpec(
        name="fno_large",
        label="FNO (large)",
        arch="FNO",
        kwargs=_fno(in_channels=2, n_modes=(32, 32), hidden_channels=32, n_layers=4),
        gamma=0.0,
    ),
    "fno_intensity_small": ModelSpec(
        name="fno_intensity_small",
        label="FNO + intensity (small)",
        arch="FNO",
        kwargs=_fno(in_channels=2, n_modes=(16, 16), hidden_channels=32, n_layers=6),
        gamma=1e-3,
    ),
    "fno_intensity_large": ModelSpec(
        name="fno_intensity_large",
        label="FNO + intensity (large)",
        arch="FNO",
        kwargs=_fno(in_channels=2, n_modes=(32, 32), hidden_channels=32, n_layers=6),
        gamma=1e-3,
    ),
    "fno_intensity_channel": ModelSpec(
        name="fno_intensity_channel",
        label="FNO + intensity channel",
        arch="FNO",
        kwargs=_fno(in_channels=3, n_modes=(16, 16), hidden_channels=32, n_layers=6),
        gamma=0.0,
    ),
    "uno": ModelSpec(
        name="uno",
        label="U-NO",
        arch="UNO",
        kwargs=dict(
            in_channels=2,
            out_channels=2,
            n_modes=(24, 24),
            hidden_channels=64,
            n_layers=6,
            uno_out_channels=[64] * 6,
            uno_n_modes=[(24, 24)] * 6,
            uno_scalings=[[1.0, 1.0]] * 6,
        ),
        gamma=0.0,
    ),
}


def get_spec(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}") from None


def build_model(name: str, device: str | None = None):
    """Instantiate one of :data:`MODELS`, on ``device`` if given."""
    spec = get_spec(name)
    from neuralop.models import FNO, UNO

    cls = {"FNO": FNO, "UNO": UNO}[spec.arch]
    model = cls(**spec.kwargs)
    if device is not None:
        model = model.to(device)
    return model


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(name: str, path: str | Path, device: str = "cpu"):
    """Build model ``name`` and load weights from ``path``."""
    import torch

    model = build_model(name, device)
    state = torch.load(str(path), map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state and "state_dict" not in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    return model


def identify_checkpoint(path: str | Path) -> list[str]:
    """Names of every variant in :data:`MODELS` whose shapes match ``path``.

    A bare ``state_dict`` records no architecture, so several variants can be
    indistinguishable; the caller has to disambiguate by other means.  An empty
    result means the checkpoint belongs to none of the known variants.
    """
    import torch

    state = torch.load(str(path), map_location="cpu", weights_only=True)
    shapes = {k: tuple(v.shape) for k, v in state.items() if hasattr(v, "shape")}

    matches = []
    for name in MODELS:
        try:
            reference = build_model(name).state_dict()
        except Exception:  # pragma: no cover - depends on neuralop internals
            continue
        ref_shapes = {k: tuple(v.shape) for k, v in reference.items() if hasattr(v, "shape")}
        if ref_shapes == shapes:
            matches.append(name)
    return matches
