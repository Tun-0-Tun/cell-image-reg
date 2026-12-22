"""Training the learned solution operators.

One loop covers all variants.  The objective is

    J(theta) = || G_theta(R u0) - R G_h u0 ||^2  +  gamma * || I_fixed - I_moving o phi ||^2

with ``gamma = 0`` for the operator-only models.  The intensity term aligns
intensities by a per-sample affine fit before comparing, so a global brightness
change between frames does not enter the loss.

Requires the ``nn`` extra.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .data.pairs import PairStore
from .data.splits import Split
from .models import build_model, count_parameters, get_spec
from .runs import Run

__all__ = ["TrainConfig", "train", "resolve_device", "warp_image", "intensity_loss"]


@dataclass
class TrainConfig:
    """Everything that determines a training run."""

    model: str = "uno"
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-3
    optimizer: str = "adam"
    weight_decay: float = 0.0
    scheduler: str = "none"  # "none" | "cosine" | "plateau"
    gamma: float | None = None  # None -> the model spec's default
    seed: int = 0
    device: str = "auto"
    num_workers: int = 0
    early_stopping_patience: int = 0  # 0 disables
    max_batches_per_epoch: int = 0  # 0 = all; >0 shortens an epoch for smoke runs
    raster_bounds: str = "fixed"
    split_scheme: str = "random"
    split_seed: int = 0
    held_out: str | None = None
    pairs_root: str | None = None  # None -> data/derived/pairs
    sequences: list[str] = field(default_factory=lambda: ["all"])
    #: 1-based epochs whose weights are kept as checkpoints/epoch_NNN.pth, for
    #: following what the model learns over training (best/last are always kept).
    save_epochs: list[int] = field(default_factory=list)
    #: >0: train on a canonical grid of this size (cellreg.inputs); 0 = the frame
    canonical_grid: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_device(device: str = "auto") -> str:
    """``auto`` picks cuda, then Apple MPS, then cpu."""
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# the intensity term
# --------------------------------------------------------------------------
def warp_image(image, displacement):
    """Sample ``image`` at ``x + u(x)``.

    ``image`` is ``(B, H, W)`` or ``(B, C, H, W)``; ``displacement`` is
    ``(B, 2, H, W)`` in pixels, ordered ``(x, y)``.  Bilinear, differentiable.
    """
    import torch
    import torch.nn.functional as F

    squeeze = image.dim() == 3
    if squeeze:
        image = image.unsqueeze(1)
    batch, _, height, width = image.shape

    ys = torch.linspace(0, height - 1, height, device=image.device)
    xs = torch.linspace(0, width - 1, width, device=image.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)

    moved = grid + displacement.permute(0, 2, 3, 1)
    normalised = torch.stack(
        [
            2.0 * moved[..., 0] / (width - 1) - 1.0,
            2.0 * moved[..., 1] / (height - 1) - 1.0,
        ],
        dim=-1,
    )
    warped = F.grid_sample(
        image, normalised, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return warped.squeeze(1) if squeeze else warped


def intensity_loss(warped, reference):
    """MSE after a per-sample affine intensity alignment ``a * warped + b``."""
    import torch

    flat_w = warped.flatten(start_dim=1)
    flat_r = reference.flatten(start_dim=1)
    mean_w = flat_w.mean(dim=1, keepdim=True)
    mean_r = flat_r.mean(dim=1, keepdim=True)
    covariance = (flat_w * flat_r).mean(dim=1, keepdim=True) - mean_w * mean_r
    variance = (flat_w**2).mean(dim=1, keepdim=True) - mean_w**2
    a = covariance / (variance + 1e-8)
    b = mean_r - a * mean_w
    aligned = a * flat_w + b
    return torch.mean((aligned - flat_r) ** 2)


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------
def _step(model, batch, gamma: float, device: str, criterion):
    inputs = batch["input"].to(device)
    targets = batch["target"].to(device)
    prediction = model(inputs)
    loss = criterion(prediction, targets)
    operator_term = float(loss.detach())

    intensity_term = 0.0
    if gamma > 0 and "images" in batch:
        images = batch["images"].to(device)
        warped = warp_image(images[:, 0], prediction)
        term = intensity_loss(warped, images[:, 1])
        intensity_term = float(term.detach())
        loss = loss + gamma * term
    return loss, operator_term, intensity_term


def train(
    cfg: TrainConfig,
    stores: dict[str, PairStore],
    split: Split,
    run: Run,
) -> dict:
    """Train one model and record everything into ``run``.  Returns the summary."""
    import torch
    from torch import nn, optim

    from .data.torch_dataset import PairDataset, make_loader

    spec = get_spec(cfg.model)
    gamma = spec.gamma if cfg.gamma is None else cfg.gamma
    device = resolve_device(cfg.device)
    set_seed(cfg.seed)

    inputs = dict(
        with_intensity_channel=spec.extra_channel == "intensity",
        with_images=gamma > 0,
        raster_bounds=cfg.raster_bounds,
        with_sdf=spec.extra_channel == "sdf",
        grid=cfg.canonical_grid,
    )
    train_set = PairDataset(stores, split, "train", **inputs)
    val_set = PairDataset(stores, split, "val", **inputs)
    train_loader = make_loader(train_set, cfg.batch_size, True, cfg.num_workers, cfg.seed)
    val_loader = make_loader(val_set, cfg.batch_size, False, cfg.num_workers, cfg.seed)

    model = build_model(cfg.model, device)
    n_params = count_parameters(model)

    optimizer = {
        "adam": optim.Adam,
        "adamw": optim.AdamW,
        "sgd": optim.SGD,
    }[cfg.optimizer](model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    scheduler = None
    if cfg.scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    elif cfg.scheduler == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

    criterion = nn.MSELoss()
    best_val = float("inf")
    best_epoch = -1
    since_improved = 0
    started = time.time()

    for epoch in range(cfg.epochs):
        train_loader.batch_sampler_ref.set_epoch(epoch)
        model.train()
        totals = np.zeros(3)
        n_batches = 0
        for batch in train_loader:
            loss, operator_term, intensity_term = _step(model, batch, gamma, device, criterion)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += (float(loss.detach()), operator_term, intensity_term)
            n_batches += 1
            if cfg.max_batches_per_epoch and n_batches >= cfg.max_batches_per_epoch:
                break
        train_loss, train_operator, train_intensity = totals / max(n_batches, 1)

        model.eval()
        val_totals = np.zeros(2)
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                loss, operator_term, _ = _step(model, batch, gamma, device, criterion)
                val_totals += (float(loss), operator_term)
                n_val += 1
                if cfg.max_batches_per_epoch and n_val >= cfg.max_batches_per_epoch:
                    break
        val_loss, val_operator = val_totals / max(n_val, 1)

        if scheduler is not None:
            scheduler.step(val_loss) if cfg.scheduler == "plateau" else scheduler.step()

        run.log(
            epoch=epoch,
            train_loss=train_loss,
            train_operator=train_operator,
            train_intensity=train_intensity,
            val_loss=val_loss,
            val_operator=val_operator,
            lr=optimizer.param_groups[0]["lr"],
            seconds=round(time.time() - started, 2),
        )

        if epoch + 1 in cfg.save_epochs:
            torch.save(model.state_dict(), run.checkpoints / f"epoch_{epoch + 1:03d}.pth")

        improved = val_loss < best_val
        if improved:
            best_val, best_epoch, since_improved = val_loss, epoch, 0
            torch.save(model.state_dict(), run.checkpoints / "best.pth")
        else:
            since_improved += 1
        if cfg.early_stopping_patience and since_improved >= cfg.early_stopping_patience:
            break

    torch.save(model.state_dict(), run.checkpoints / "last.pth")
    (run.dir / "split.json").write_text(split.to_json())

    return {
        "model": cfg.model,
        "label": spec.label,
        "n_params": n_params,
        "gamma": gamma,
        "raster_bounds": cfg.raster_bounds,
        "device": device,
        "epochs_run": epoch + 1,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "train_seconds": round(time.time() - started, 2),
        "split": {"scheme": split.scheme, "held_out": split.held_out, **split.counts()},
        "checkpoint": str(Path(run.checkpoints / "best.pth").relative_to(run.dir)),
    }
