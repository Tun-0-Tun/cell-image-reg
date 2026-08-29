"""The four live-cell sequences, and how to load one.

The paper calls the sequences B1..B4; the microscope named them Series015,
Series020-021, Series036 and Series060.  The mapping is fixed here and used
everywhere, so no figure or table has to repeat it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import paths


@dataclass(frozen=True)
class Sequence:
    """One time-lapse sequence, rigidly aligned (``_RA`` in the source data)."""

    sid: str  # paper id, e.g. "B1"
    source: str  # acquisition id, e.g. "Series015"

    @property
    def dir(self) -> Path:
        return paths.SEQUENCES_RAW / self.source

    @property
    def mask_path(self) -> Path:
        return self.dir / "mask.tif"

    @property
    def image_path(self) -> Path:
        return self.dir / "image.tif"

    def landmark_path(self, kind: str) -> Path:
        assert kind in ("I", "B", "L")
        return self.dir / f"spots{kind}.mat"

    def exists(self) -> bool:
        return self.mask_path.exists()


#: Order matters: it is the column order of Table 2 in the paper.
SEQUENCES: tuple[Sequence, ...] = (
    Sequence("B1", "Series015"),
    Sequence("B2", "Series020-021"),
    Sequence("B3", "Series036"),
    Sequence("B4", "Series060"),
)

_BY_KEY = {s.sid: s for s in SEQUENCES} | {s.source: s for s in SEQUENCES}


def get(key: str) -> Sequence:
    """Look a sequence up by paper id (``B1``) or source name (``Series015``)."""
    try:
        return _BY_KEY[key]
    except KeyError:
        raise KeyError(f"unknown sequence {key!r}; known: {sorted(_BY_KEY)}") from None


def resolve(keys: list[str] | None) -> list[Sequence]:
    """``None`` or ``["all"]`` means every sequence, in paper order."""
    if not keys or list(keys) == ["all"]:
        return list(SEQUENCES)
    return [get(k) for k in keys]


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def _read_stack(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    arr = np.asarray(imageio.imread(str(path)))
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"{path} must be a multi-frame stack, got shape {arr.shape}")
    return arr


@lru_cache(maxsize=8)
def load_masks(source: str) -> np.ndarray:
    """Binary nucleus masks of one sequence as ``(T, H, W)`` bool."""
    return _read_stack(get(source).mask_path) > 0


@lru_cache(maxsize=8)
def load_images(source: str) -> np.ndarray:
    """Intensity frames of one sequence as ``(T, H, W)`` float32 in [0, 1]."""
    raw = _read_stack(get(source).image_path).astype(np.float32)
    hi = float(raw.max())
    return raw / hi if hi > 0 else raw


def load_landmarks(source: str, kind: str) -> np.ndarray:
    """Annotated landmarks as ``(T, n_points, 2)``.

    ``kind`` is ``I`` (inner grid intersections), ``B`` (boundary endpoints) or
    ``L`` (points along the laser-etched lines).  Coordinates are (x, y) in the
    rigidly aligned frame.  The last frame is dropped, as in the original
    evaluation script: it holds a trailing entry with no matching field.
    """
    from scipy import io as spio

    mat = spio.loadmat(str(get(source).landmark_path(kind)))
    spots = np.stack(mat["spotsRA"][0])[:, :, :2]
    return spots[:-1].astype(np.float64)


def frame_count(source: str) -> int:
    return int(load_masks(source).shape[0])


def frame_shape(source: str) -> tuple[int, int]:
    _, h, w = load_masks(source).shape
    return int(h), int(w)
