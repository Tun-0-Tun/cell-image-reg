"""Synthetic nuclei for training an operator without real cells.

A pair is two masks of one random smooth shape: the second moved by a smooth
boundary displacement (contour harmonics 0..8), each with its own
segmentation noise (harmonics above 8, normal to the contour).  From the masks
on, everything is the real pipeline: the datum comes from
:func:`cellreg.contours.extract.boundary_displacement` (nearest-point
matching) and the target from :func:`cellreg.fem.operator.solve_pair`, so the
network is trained on exactly what it would see on a real pair.

Calibration matches the datum's contour spectrum to that of real neighbouring
frames, harmonic by harmonic: the motion amplitudes to the low harmonics, the
noise to the high ones.  It uses the masks only, never the landmarks.  The
matching step distorts the spectrum (it drops tangential motion), so the
amplitudes are corrected multiplicatively a few times rather than set once.

Pairs are stored in the PairStore layout, one store per real frame shape, so
training and evaluation need nothing new.  Frame shapes and nucleus sizes are
taken from the masks: a synthetic nucleus has the size range of the real ones
in a frame of the same size.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import sequences
from .contours.extract import boundary_displacement
from .eval_spectrum import _weights
from .fem.operator import FEMConfig, solve_pair

__all__ = ["SynthConfig", "generate_pair", "datum_power", "real_power", "calibrate", "build"]

LOW = 8  # last motion harmonic; noise starts above
N_HARMONICS = 51  # rfft of 100 contour samples


@dataclass
class SynthConfig:
    radius: tuple[float, float] = (100.0, 170.0)  # px; real nuclei are 115-158
    radius_frac: tuple[float, float] = (0.30, 0.45)  # of the shorter frame side, as in the data
    aspect: tuple[float, float] = (1.1, 2.0)  # real m=2 relative amplitude ~0.2
    shape_amplitude: float = 0.06  # relative std of shape harmonic 3, falling as (3/m)^3 to m=11
    #: std of the vector displacement in contour harmonics 0..LOW, px (calibrated)
    motion: list[float] = field(default_factory=lambda: [0.5] * (LOW + 1))
    #: std of the normal segmentation noise in harmonics LOW+1..50 per frame, px (calibrated)
    noise: list[float] = field(default_factory=lambda: [0.1] * (N_HARMONICS - LOW - 1))
    spread: float = 0.5  # log-normal per-pair scale of motion and of noise
    vertices: int = 720
    frame_shapes: list[tuple[int, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _series(rng, stds, first: int, theta: np.ndarray, dim: int) -> np.ndarray:
    """Random periodic function: sum of harmonics ``first..`` with these stds."""
    out = np.zeros((len(theta), dim))
    for m, std in enumerate(stds, start=first):
        a, b = rng.normal(0.0, std, size=(2, dim))
        out += np.outer(np.cos(m * theta), a) + np.outer(np.sin(m * theta), b)
    return out


def _mask(contour: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    from skimage.draw import polygon2mask

    return ~polygon2mask(shape, contour[:, ::-1])  # stored convention: True on background


def _normals(contour: np.ndarray) -> np.ndarray:
    tangent = np.roll(contour, -1, axis=0) - np.roll(contour, 1, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


def generate_pair(rng: np.random.Generator, cfg: SynthConfig, shape: tuple[int, int]):
    """``(mask_domain, mask_target)``: the field maps the domain nucleus onto the target."""
    height, width = shape
    theta = np.linspace(0, 2 * np.pi, cfg.vertices, endpoint=False)
    low = max(cfg.radius[0], cfg.radius_frac[0] * min(shape))
    high = max(low, min(cfg.radius[1], cfg.radius_frac[1] * min(shape)))
    for _ in range(100):
        r0 = rng.uniform(low, high)
        aspect = rng.uniform(*cfg.aspect)
        relative = 1 + _series(rng, [cfg.shape_amplitude * (3 / m) ** 3 for m in range(3, 12)],
                               3, theta, 1)[:, 0]
        local = np.stack([r0 * np.sqrt(aspect) * np.cos(theta),
                          r0 / np.sqrt(aspect) * np.sin(theta)], axis=1) * relative[:, None]
        angle = rng.uniform(0, 2 * np.pi)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        centre = np.array([width, height]) / 2 + rng.normal(0, 5, 2)
        contour = local @ rotation.T + centre

        normal = _normals(contour)
        motion = np.exp(rng.normal(0, cfg.spread)) * _series(rng, cfg.motion, 0, theta, 1) * normal
        noise = np.exp(rng.normal(0, cfg.spread))
        domain = contour + noise * _series(rng, cfg.noise, LOW + 1, theta, 1) * normal
        target = contour + motion + noise * _series(rng, cfg.noise, LOW + 1, theta, 1) * normal

        both = np.concatenate([domain, target])
        if both.min() >= 2 and (both[:, 0] <= width - 3).all() and (both[:, 1] <= height - 3).all():
            return _mask(domain, shape), _mask(target, shape)
    raise RuntimeError(f"no synthetic nucleus fits a {shape} frame")


def datum_power(nodes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mean-square displacement (px^2) per contour harmonic: ``[x/y components, normal component]``.

    The x/y spectrum is the one :func:`smooth_boundary` filters.  Calibration
    uses the normal one: a normal displacement of harmonic m lands in harmonics
    m-1 and m+1 of the x/y components (the normal itself turns once around the
    contour), so x/y would mix neighbouring harmonics of the generator.
    """
    values = np.asarray(values, dtype=float)
    weights = _weights(len(values))
    xy = (weights[:, None] * np.abs(np.fft.rfft(values, axis=0)) ** 2).sum(axis=1)
    normal = (values * _normals(np.asarray(nodes, dtype=float))).sum(axis=1)
    return np.stack([xy, weights * np.abs(np.fft.rfft(normal)) ** 2])


def real_power(n_points: int = 100) -> np.ndarray:
    """Datum spectra of neighbouring real frames, ``(2, harmonics)``; each sequence weighs the same."""
    per_sequence = []
    for seq in sequences.SEQUENCES:
        masks = sequences.load_masks(seq.source)
        per_sequence.append(np.mean([
            datum_power(*boundary_displacement(masks[t + 1], masks[t], n_points))
            for t in range(len(masks) - 1)
        ], axis=0))
    return np.mean(per_sequence, axis=0)


def real_frame_shapes() -> list[tuple[int, int]]:
    return [tuple(int(v) for v in sequences.load_masks(s.source).shape[1:]) for s in sequences.SEQUENCES]


def synthetic_power(cfg: SynthConfig, n_pairs: int, seed: int, n_points: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    powers = []
    for k in range(n_pairs):
        domain, target = generate_pair(rng, cfg, cfg.frame_shapes[k % len(cfg.frame_shapes)])
        powers.append(datum_power(*boundary_displacement(domain, target, n_points)))
    return np.mean(powers, axis=0)


def calibrate(cfg: SynthConfig, target: np.ndarray, n_pairs: int = 300, iterations: int = 8,
              seed: int = 0, log=print) -> tuple[SynthConfig, list[np.ndarray]]:
    """Scale motion and noise per harmonic until the normal datum spectrum matches.

    ``target`` is the normal spectrum of :func:`real_power`; ``history`` holds
    the ``(2, harmonics)`` synthetic spectra of every iteration.
    """
    if not cfg.frame_shapes:
        cfg.frame_shapes = real_frame_shapes()
    # start: a scalar harmonic with std s carries s^2 of mean-square displacement;
    # the noise of both frames enters the datum
    cfg.motion = list(np.sqrt(target[: LOW + 1]))
    cfg.noise = list(np.sqrt(target[LOW + 1 :] / 2))
    history = []
    for it in range(iterations + 1):
        # the same draws every iteration, so the update chases the amplitudes,
        # not the sampling noise; damped, because motion leaks into the high band
        both = synthetic_power(cfg, n_pairs, seed)
        history.append(both)
        power = both[1]
        ratio = np.clip(np.sqrt(target / power), 0.25, 4.0) ** 0.7
        log(f"  iteration {it}: low {power[1:LOW + 1].sum():.3f}/{target[1:LOW + 1].sum():.3f} px^2, "
            f"high {power[LOW + 1:].sum():.3f}/{target[LOW + 1:].sum():.3f} px^2")
        if it < iterations:
            cfg.motion = list(np.asarray(cfg.motion) * ratio[: LOW + 1])
            cfg.noise = list(np.asarray(cfg.noise) * ratio[LOW + 1 :])
    # the check: the calibrated generator on draws it was not tuned on
    history.append(synthetic_power(cfg, n_pairs, seed + 1))
    return cfg, history


def build(cfg: SynthConfig, n_pairs: int, root: Path, seed: int = 0, dtype: str = "float32",
          fem: FEMConfig | None = None, progress: bool = True) -> dict[str, int]:
    """Generate and solve ``n_pairs`` pairs, split evenly over the frame shapes."""
    fem = fem or FEMConfig()
    rng = np.random.default_rng(seed)
    counts = {}
    for b, shape in enumerate(cfg.frame_shapes):
        n = n_pairs // len(cfg.frame_shapes) + (b < n_pairs % len(cfg.frame_shapes))
        name = f"synth-{shape[0]}x{shape[1]}"
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        targets = np.lib.format.open_memmap(out / "targets.npy", mode="w+", dtype=np.dtype(dtype),
                                            shape=(n, *shape, 2))
        nodes = np.zeros((n, fem.n_points, 2), dtype=np.float32)
        values = np.zeros_like(nodes)
        iterator = range(n)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc=name, leave=False)
        failed = 0
        for k in iterator:
            while True:
                domain, target = generate_pair(rng, cfg, shape)
                try:
                    field_, (nodes[k], values[k]) = solve_pair(domain, target, fem, return_boundary=True)
                    break
                except Exception:  # a mesher failure on an odd shape: draw another
                    failed += 1
            targets[k] = field_.astype(dtype)
        targets.flush()
        np.savez_compressed(out / "boundary.npz", nodes=nodes, values=values)
        meta = {
            "source": name, "sid": name, "synthetic": True, "n_pairs": n,
            "frame_shape": list(shape), "pairs": [[k, k] for k in range(n)],
            "dtype": dtype, "fem": fem.to_dict(), "generator": cfg.to_dict(),
            "seed": seed, "failed_draws": failed,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        counts[name] = n
    return counts
