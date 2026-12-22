"""Torch dataset over the built pairs.

Two things this fixes relative to the original loader:

* The four sequences have different frame sizes, so a batch must not mix them.
  The original handled this by grouping inside ``collate_fn`` and then
  returning ``collated_batches[0]`` -- silently dropping every group but the
  first, so part of each batch never contributed a gradient.  Here a batch
  sampler draws each batch from one sequence, and nothing is discarded.

* The Dirichlet datum is rasterised on the fly from the stored points instead of
  being kept on disk as a dense, almost-empty image.

Requires the ``nn`` extra.
"""

from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset, Sampler

from .. import sequences
from ..fem.operator import rasterize_boundary
from ..inputs import field_to_grid, make_input
from .pairs import PairStore
from .splits import Split

__all__ = ["PairDataset", "SequenceBatchSampler", "make_loader"]


class PairDataset(Dataset):
    """Boundary datum -> FEM field, for one part of a split.

    Each item is a dict with

        ``input``   ``(C, H, W)``  rasterised Dirichlet datum, C = 2 or 3
        ``target``  ``(2, H, W)``  FEM reference field
        ``images``  ``(2, H, W)``  the two frames, only if ``with_images``
        ``source``  sequence name, used by the batch sampler
    """

    def __init__(
        self,
        stores: dict[str, PairStore],
        split: Split,
        part: str,
        with_intensity_channel: bool = False,
        with_images: bool = False,
        raster_bounds: str = "fixed",
        with_sdf: bool = False,
        grid: int = 0,
    ):
        self.stores = stores
        self.with_sdf = with_sdf
        self.grid = grid
        self.with_intensity_channel = with_intensity_channel
        self.with_images = with_images
        self.raster_bounds = raster_bounds

        self.items: list[tuple[str, int]] = [
            (source, int(k))
            for source, indices in split.parts.get(part, {}).items()
            for k in indices
        ]
        if not self.items:
            raise ValueError(f"split part {part!r} is empty")

    def __len__(self) -> int:
        return len(self.items)

    def source_of(self, index: int) -> str:
        return self.items[index][0]

    def __getitem__(self, index: int) -> dict:
        import torch

        source, k = self.items[index]
        store = self.stores[source]
        height, width = store.shape

        target = np.asarray(store.targets[k], dtype=np.float32)
        if self.with_sdf or self.grid:
            built, window = make_input(store.nodes[k], store.values[k], (height, width),
                                       self.raster_bounds, with_sdf=self.with_sdf, grid=self.grid)
            channels = list(built)
            if window is not None:
                target = field_to_grid(target, window, self.grid)
        else:
            boundary = rasterize_boundary(
                store.nodes[k], store.values[k], (height, width), self.raster_bounds
            )
            channels = [boundary[..., 0], boundary[..., 1]]

        frame_i, frame_j = (int(v) for v in store.index[k])
        images = None
        if self.with_intensity_channel or self.with_images:
            stack = sequences.load_images(source)
            # (moving, fixed): the field maps frame j onto frame i, so warping
            # frame i by it should reproduce frame j.
            images = np.stack([stack[frame_i], stack[frame_j]])

        if self.with_intensity_channel:
            # The extra channel carries the frame the problem is posed on.
            # The original code left this choice undocumented; see
            # docs/paper-todo-answers.md.
            channels.append(images[1])

        item = {
            "input": torch.from_numpy(np.stack(channels)).float(),
            "target": torch.from_numpy(np.ascontiguousarray(target)).permute(2, 0, 1),
            "source": source,
        }
        if self.with_images:
            item["images"] = torch.from_numpy(images).float()
        return item


class SequenceBatchSampler(Sampler[list[int]]):
    """Batches drawn from a single sequence, so frame sizes always agree."""

    def __init__(
        self,
        dataset: PairDataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        self.by_source: dict[str, list[int]] = {}
        for index, (source, _) in enumerate(dataset.items):
            self.by_source.setdefault(source, []).append(index)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        batches: list[list[int]] = []
        for indices in self.by_source.values():
            order = np.asarray(indices)
            if self.shuffle:
                order = order[rng.permutation(len(order))]
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size].tolist()
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)
        if self.shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())


def make_loader(
    dataset: PairDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    seed: int = 0,
):
    """DataLoader with the sequence-aware batch sampler."""
    from torch.utils.data import DataLoader

    sampler = SequenceBatchSampler(dataset, batch_size, shuffle=shuffle, seed=seed)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=_collate,
    )
    loader.batch_sampler_ref = sampler  # so the train loop can call set_epoch
    return loader


def _collate(items: list[dict]) -> dict:
    import torch

    out = {
        "input": torch.stack([i["input"] for i in items]),
        "target": torch.stack([i["target"] for i in items]),
        "source": items[0]["source"],
    }
    if "images" in items[0]:
        out["images"] = torch.stack([i["images"] for i in items])
    return out
