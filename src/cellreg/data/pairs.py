"""Building the supervised dataset: contour pairs and their FEM reference fields.

Storage is split by information content.  The Dirichlet datum is a handful of
points, so it is stored as points and rasterised on the fly; only the dense FEM
field is written to disk.  That is a ~800x saving on the input side against the
original layout, which rasterised both and wrote one ``.npy`` per pair.

Layout, one directory per sequence::

    data/derived/pairs/<source>/
        index.csv      pair_id, i, j          (frame indices of the pair)
        boundary.npz   nodes, values          (n_pairs, P, 2) each
        targets.npy    FEM fields             (n_pairs, H, W, 2), memory-mapped
        meta.json      FEM config, mesh sizes, shape, dtype
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .. import paths, sequences
from ..fem.operator import FEMConfig, solve_pair

__all__ = ["PairIndex", "enumerate_pairs", "build_sequence", "load_pairs", "PairStore"]


def enumerate_pairs(n_frames: int, stride: int = 1, max_pairs: int | None = None) -> list[tuple[int, int]]:
    """All unordered within-sequence frame pairs ``(i, j)`` with ``i < j``.

    ``stride`` keeps only every ``stride``-th frame, which is how the laptop
    profile shrinks the dataset without changing its structure.  ``max_pairs``
    truncates, keeping an even spread rather than a prefix.
    """
    frames = list(range(0, n_frames, stride))
    pairs = list(combinations(frames, 2))
    if max_pairs is not None and len(pairs) > max_pairs:
        keep = np.linspace(0, len(pairs) - 1, max_pairs).round().astype(int)
        pairs = [pairs[i] for i in keep]
    return pairs


@dataclass
class PairIndex:
    """The pairs of one sequence, with the frames they came from."""

    source: str
    pairs: list[tuple[int, int]]

    def __len__(self) -> int:
        return len(self.pairs)


class PairStore:
    """Read access to one sequence's built pairs."""

    def __init__(self, source: str, root: Path | None = None):
        self.source = source
        self.dir = (root or paths.PAIRS) / source
        if not (self.dir / "meta.json").exists():
            raise FileNotFoundError(
                f"no built pairs for {source} at {self.dir}; run `cellreg build-pairs` first"
            )
        self.meta = json.loads((self.dir / "meta.json").read_text())
        boundary = np.load(self.dir / "boundary.npz")
        self.nodes = boundary["nodes"]
        self.values = boundary["values"]
        self.index = np.array(self.meta["pairs"], dtype=int)  # (n, 2) of (i, j)
        self._targets: np.ndarray | None = None

    @property
    def targets(self) -> np.ndarray:
        """Memory-mapped ``(n_pairs, H, W, 2)`` FEM fields."""
        if self._targets is None:
            self._targets = np.load(self.dir / "targets.npy", mmap_mode="r")
        return self._targets

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.meta["frame_shape"])  # type: ignore[return-value]

    def __len__(self) -> int:
        return len(self.index)


def build_sequence(
    source: str,
    cfg: FEMConfig | None = None,
    stride: int = 1,
    max_pairs: int | None = None,
    dtype: str = "float32",
    root: Path | None = None,
    progress: bool = True,
    on_pair=None,
) -> Path:
    """Solve the FEM problem for every pair of one sequence and store the result.

    Returns the directory written.  Existing output is overwritten.
    """
    cfg = cfg or FEMConfig()
    masks = sequences.load_masks(source)
    n_frames, height, width = masks.shape
    pairs = enumerate_pairs(n_frames, stride=stride, max_pairs=max_pairs)

    out_dir = (root or paths.PAIRS) / source
    paths.ensure(out_dir)

    targets = np.lib.format.open_memmap(
        out_dir / "targets.npy",
        mode="w+",
        dtype=np.dtype(dtype),
        shape=(len(pairs), height, width, 2),
    )
    nodes = np.zeros((len(pairs), cfg.n_points, 2), dtype=np.float32)
    values = np.zeros((len(pairs), cfg.n_points, 2), dtype=np.float32)

    iterator = enumerate(pairs)
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, total=len(pairs), desc=f"FEM {source}", leave=False)

    mesh_sizes: list[tuple[int, int]] = []
    for k, (i, j) in iterator:
        # Domain is frame j, target is frame i: the backward field of the
        # original pipeline.  See fem.operator.solve_pair.
        field_, (node_k, value_k) = solve_pair(masks[j], masks[i], cfg, return_boundary=True)
        targets[k] = field_.astype(dtype)
        nodes[k] = node_k
        values[k] = value_k
        mesh_sizes.append((cfg.stats.get("n_nodes", 0), cfg.stats.get("n_triangles", 0)))
        if on_pair is not None:
            on_pair(k, (i, j))

    targets.flush()
    np.savez_compressed(out_dir / "boundary.npz", nodes=nodes, values=values)

    mesh_array = np.array(mesh_sizes)
    meta = {
        "source": source,
        "sid": sequences.get(source).sid,
        "n_frames": int(n_frames),
        "frame_shape": [int(height), int(width)],
        "n_pairs": len(pairs),
        "pairs": [[int(i), int(j)] for i, j in pairs],
        "stride": stride,
        "max_pairs": max_pairs,
        "dtype": dtype,
        "fem": cfg.to_dict(),
        "mesh": {
            "nodes_mean": float(mesh_array[:, 0].mean()) if len(mesh_array) else 0.0,
            "nodes_min": int(mesh_array[:, 0].min()) if len(mesh_array) else 0,
            "nodes_max": int(mesh_array[:, 0].max()) if len(mesh_array) else 0,
            "triangles_mean": float(mesh_array[:, 1].mean()) if len(mesh_array) else 0.0,
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    import pandas as pd

    pd.DataFrame(
        {"pair_id": range(len(pairs)), "i": [p[0] for p in pairs], "j": [p[1] for p in pairs]}
    ).to_csv(out_dir / "index.csv", index=False)

    return out_dir


def load_pairs(sources: list[str] | None = None, root: Path | None = None) -> dict[str, PairStore]:
    """Open every built sequence, keyed by source name.

    Under a ``root`` that holds no real sequence (the synthetic pairs), ``all``
    means every store found there and other names are taken as they are.
    """
    if root is not None and not any((root / s.source).is_dir() for s in sequences.SEQUENCES):
        names = (sorted(p.parent.name for p in root.glob("*/meta.json"))
                 if not sources or list(sources) == ["all"] else list(sources))
        return {name: PairStore(name, root) for name in names}
    seqs = sequences.resolve(sources)
    return {s.source: PairStore(s.source, root) for s in seqs}
