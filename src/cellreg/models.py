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
    #: what a third input channel carries: the frame image ("intensity") or the
    #: signed distance to the contour ("sdf", see cellreg.inputs)
    third: str = "intensity"

    @property
    def in_channels(self) -> int:
        return int(self.kwargs["in_channels"])

    @property
    def extra_channel(self) -> str | None:
        return self.third if self.in_channels == 3 else None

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


def _uno_with_modes(modes: int, hidden: int = 64, suffix: str = "") -> ModelSpec:
    """U-NO with a different spectral truncation.

    Varying the number of retained modes is the experiment the manuscript's
    Discussion calls the direct test of its proposed mechanism.  If the
    operator's sensitivity inside the nucleus comes from mixing information
    through global Fourier modes, it has to follow this number.

    At fixed ``hidden`` the parameter count scales roughly as ``modes**2``, so
    the plain sweep confounds spectral truncation with capacity: 4 modes is
    0.5M parameters and 32 modes is 25M.  The ``_matched`` variants hold the
    parameter count near the baseline's 14.4M by adjusting ``hidden``, which is
    what separates the two explanations.
    """
    return ModelSpec(
        name=f"uno_modes{modes}{suffix}",
        label=f"U-NO ({modes} modes{', matched' if suffix else ''})",
        arch="UNO",
        kwargs=dict(
            in_channels=2,
            out_channels=2,
            n_modes=(modes, modes),
            hidden_channels=hidden,
            n_layers=6,
            uno_out_channels=[hidden] * 6,
            uno_n_modes=[(modes, modes)] * 6,
            uno_scalings=[[1.0, 1.0]] * 6,
        ),
        gamma=0.0,
    )


#: Plain sweep: modes vary, width fixed, so parameters vary with the modes.
MODELS.update({f"uno_modes{m}": _uno_with_modes(m) for m in (4, 8, 16, 32)})

#: Capacity-matched controls, both within 3% of the baseline's 14.4M parameters.
MODELS["uno_modes8_matched"] = _uno_with_modes(8, hidden=184, suffix="_matched")
MODELS["uno_modes32_matched"] = _uno_with_modes(32, hidden=48, suffix="_matched")


#: For training on synthetic nuclei: the same architectures with the signed
#: distance to the contour as a third channel (cellreg.inputs).
MODELS["uno_sdf"] = ModelSpec(
    name="uno_sdf", label="U-NO + SDF", arch="UNO",
    kwargs={**MODELS["uno"].kwargs, "in_channels": 3}, third="sdf",
)
MODELS["fno_small_sdf"] = ModelSpec(
    name="fno_small_sdf", label="FNO (small) + SDF", arch="FNO",
    kwargs={**MODELS["fno_small"].kwargs, "in_channels": 3}, third="sdf",
)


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
