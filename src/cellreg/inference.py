"""Applying an operator to a whole sequence.

Both the accuracy evaluation and the sensitivity study need the same object:
the stack of displacement fields for consecutive frames of a sequence, where
field ``t`` maps frame ``t+1`` onto frame ``t``.  ``fem_sequence_fields`` and
``model_sequence_fields`` produce it for the two kinds of operator, from the
same masks, so the two are always compared on identical inputs.
"""

from __future__ import annotations

import numpy as np

from . import sequences
from .contours.extract import boundary_displacement
from .fem.operator import FEMConfig, rasterize_boundary, solve_pair
from .inputs import field_from_grid, make_input

__all__ = [
    "boundary_inputs",
    "fem_sequence_fields",
    "model_sequence_fields",
    "sequence_fields",
]


def boundary_inputs(masks: np.ndarray, cfg: FEMConfig | None = None) -> np.ndarray:
    """Rasterised Dirichlet data for consecutive frames, ``(T-1, H, W, 2)``."""
    cfg = cfg or FEMConfig()
    height, width = masks.shape[1:]
    out = np.zeros((len(masks) - 1, height, width, 2), dtype=np.float32)
    for t in range(len(masks) - 1):
        nodes, values = boundary_displacement(masks[t + 1], masks[t], cfg.n_points)
        out[t] = rasterize_boundary(nodes, values, (height, width), cfg.raster_bounds)
    return out


def fem_sequence_fields(
    masks: np.ndarray, cfg: FEMConfig | None = None, progress: bool = False
) -> np.ndarray:
    """FEM fields for consecutive frames, ``(T-1, H, W, 2)``."""
    cfg = cfg or FEMConfig()
    iterator = range(len(masks) - 1)
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc="FEM", leave=False)
    return np.stack([solve_pair(masks[t + 1], masks[t], cfg) for t in iterator])


def model_sequence_fields(
    model,
    masks: np.ndarray,
    images: np.ndarray | None = None,
    cfg: FEMConfig | None = None,
    device: str = "cpu",
    batch_size: int = 8,
    progress: bool = False,
    in_channels: int | None = None,
    extra: str | None = "intensity",
    grid: int = 0,
) -> np.ndarray:
    """Predicted fields for consecutive frames, ``(T-1, H, W, 2)``.

    ``images`` is required only for a model with an intensity channel; the
    channel carries the frame the problem is posed on, i.e. frame ``t+1``.
    ``extra="sdf"`` and ``grid`` build the inputs of the synthetic-trained
    models (cellreg.inputs); ``grid`` fields are mapped back onto the frame.
    """
    import torch

    windows = None
    if extra == "sdf" or grid:
        cfg = cfg or FEMConfig()
        built = [
            make_input(*boundary_displacement(masks[t + 1], masks[t], cfg.n_points),
                       masks.shape[1:], cfg.raster_bounds, with_sdf=extra == "sdf", grid=grid)
            for t in range(len(masks) - 1)
        ]
        tensor = torch.from_numpy(np.stack([b[0] for b in built]))
        windows = [b[1] for b in built]
        in_channels = tensor.shape[1]
    else:
        inputs = boundary_inputs(masks, cfg)  # (T-1, H, W, 2)
        tensor = torch.from_numpy(inputs).float().permute(0, 3, 1, 2)  # (T-1, 2, H, W)
        if in_channels is None:
            in_channels = _model_in_channels(model)
    if in_channels == 3 and extra == "intensity":
        if images is None:
            raise ValueError("this model takes an intensity channel; pass images=")
        image_channel = torch.from_numpy(images[1:]).float().unsqueeze(1)  # frame t+1
        tensor = torch.cat([tensor, image_channel], dim=1)
    elif in_channels not in (2, 3):
        raise ValueError(f"unsupported input channel count {in_channels}")

    model = model.to(device).eval()
    chunks = range(0, len(tensor), batch_size)
    if progress:
        from tqdm import tqdm

        chunks = tqdm(chunks, desc="model", leave=False)

    outputs = []
    with torch.no_grad():
        for start in chunks:
            batch = tensor[start : start + batch_size].to(device)
            outputs.append(model(batch).permute(0, 2, 3, 1).cpu().numpy())
    fields = np.concatenate(outputs, axis=0).astype(np.float32)
    if grid:
        fields = np.stack([field_from_grid(f, w, masks.shape[1:]) for f, w in zip(fields, windows, strict=True)])
    return fields


def _model_in_channels(model) -> int:
    """Best-effort guess, used only when the caller does not know the spec.

    neuralop lifts the input in its first convolution, so the input width is
    that layer's second dimension.
    """
    for module in model.modules():
        weight = getattr(module, "weight", None)
        if weight is not None and weight.dim() >= 2 and weight.shape[1] in (2, 3):
            return int(weight.shape[1])
    raise ValueError("could not infer the model's input channel count; pass in_channels=")


def sequence_fields(
    operator: str,
    source: str,
    masks: np.ndarray | None = None,
    checkpoint: str | None = None,
    model_name: str | None = None,
    cfg: FEMConfig | None = None,
    device: str = "cpu",
    progress: bool = False,
    grid: int = 0,
) -> np.ndarray:
    """Fields for one sequence from either operator.

    ``operator`` is ``"fem"`` or a model name from :data:`cellreg.models.MODELS`;
    for a model, ``checkpoint`` is required.  ``masks`` overrides the sequence's
    own masks, which is how the perturbed variants are evaluated.
    """
    masks = sequences.load_masks(source) if masks is None else masks

    if operator == "fem":
        return fem_sequence_fields(masks, cfg, progress=progress)

    from .models import get_spec, load_checkpoint

    name = model_name or operator
    if checkpoint is None:
        raise ValueError(f"operator {operator!r} needs a checkpoint")
    spec = get_spec(name)
    model = load_checkpoint(name, checkpoint, device)
    images = sequences.load_images(source) if spec.extra_channel == "intensity" else None
    return model_sequence_fields(
        model,
        masks,
        images=images,
        cfg=cfg,
        device=device,
        progress=progress,
        in_channels=spec.in_channels,
        extra=spec.extra_channel,
        grid=grid,
    )
