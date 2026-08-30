"""Train / validation / test splits.

Three schemes, because the choice is itself a result in the paper:

``random``
    The original: shuffle all pairs and cut 70/15/15.  A frame appears in
    training and in test pairs at the same time, so the reported accuracy does
    not demonstrate generalisation.  Kept to reproduce the published numbers.

``frame_disjoint``
    Frames are split first; a pair is used only if both of its frames fall in
    the same part.  Removes the leak within a sequence, at the cost of pairs.

``loso``
    Leave one sequence out: train on three sequences, test on the fourth.
    This is the protocol the missing Table 5 of the paper needs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .pairs import PairStore

__all__ = ["Split", "make_split", "SPLIT_SCHEMES"]

SPLIT_SCHEMES = ("random", "frame_disjoint", "loso")
Part = Literal["train", "val", "test"]


@dataclass
class Split:
    """Which pairs of which sequence belong to which part."""

    scheme: str
    seed: int
    #: part -> source -> array of pair indices into that sequence's PairStore
    parts: dict[str, dict[str, np.ndarray]]
    held_out: str | None = None

    def counts(self) -> dict[str, int]:
        return {part: int(sum(len(v) for v in by_seq.values())) for part, by_seq in self.parts.items()}

    def to_json(self) -> str:
        return json.dumps(
            {
                "scheme": self.scheme,
                "seed": self.seed,
                "held_out": self.held_out,
                "counts": self.counts(),
                "parts": {
                    part: {src: idx.tolist() for src, idx in by_seq.items()}
                    for part, by_seq in self.parts.items()
                },
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> Split:
        raw = json.loads(text)
        return cls(
            scheme=raw["scheme"],
            seed=raw["seed"],
            held_out=raw.get("held_out"),
            parts={
                part: {src: np.asarray(idx, dtype=int) for src, idx in by_seq.items()}
                for part, by_seq in raw["parts"].items()
            },
        )


def make_split(
    stores: dict[str, PairStore],
    scheme: str = "random",
    seed: int = 0,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    held_out: str | None = None,
) -> Split:
    """Build a split over the pairs of the given sequences."""
    if scheme not in SPLIT_SCHEMES:
        raise ValueError(f"scheme must be one of {SPLIT_SCHEMES}, got {scheme!r}")
    if scheme == "loso" and held_out is None:
        raise ValueError("scheme 'loso' needs held_out=<sequence>")
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"ratios must sum to 1, got {ratios}")

    rng = np.random.default_rng(seed)
    builder = {
        "random": _split_random,
        "frame_disjoint": _split_frame_disjoint,
        "loso": _split_loso,
    }[scheme]
    parts = builder(stores, rng, ratios, held_out)
    return Split(scheme=scheme, seed=seed, parts=parts, held_out=held_out)


def _empty_parts() -> dict[str, dict[str, np.ndarray]]:
    return {"train": {}, "val": {}, "test": {}}


def _cut(n: int, rng: np.random.Generator, ratios: tuple[float, float, float]):
    order = rng.permutation(n)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


def _split_random(stores, rng, ratios, held_out):
    parts = _empty_parts()
    for source, store in stores.items():
        train, val, test = _cut(len(store), rng, ratios)
        parts["train"][source] = np.sort(train)
        parts["val"][source] = np.sort(val)
        parts["test"][source] = np.sort(test)
    return parts


def _split_frame_disjoint(stores, rng, ratios, held_out):
    parts = _empty_parts()
    for source, store in stores.items():
        frames = np.unique(store.index)
        f_train, f_val, f_test = _cut(len(frames), rng, ratios)
        groups = {
            "train": set(frames[f_train].tolist()),
            "val": set(frames[f_val].tolist()),
            "test": set(frames[f_test].tolist()),
        }
        for part, allowed in groups.items():
            keep = [
                k for k, (i, j) in enumerate(store.index) if int(i) in allowed and int(j) in allowed
            ]
            parts[part][source] = np.asarray(keep, dtype=int)
    return parts


def _split_loso(stores, rng, ratios, held_out):
    if held_out not in stores:
        raise KeyError(f"held-out sequence {held_out!r} is not among {sorted(stores)}")
    parts = _empty_parts()
    # The held-out sequence is the test set in full; the rest is split
    # train/val so that early stopping never sees the held-out sequence.
    inner = ratios[0] / (ratios[0] + ratios[1])
    for source, store in stores.items():
        if source == held_out:
            parts["test"][source] = np.arange(len(store))
            continue
        order = rng.permutation(len(store))
        n_train = int(len(store) * inner)
        parts["train"][source] = np.sort(order[:n_train])
        parts["val"][source] = np.sort(order[n_train:])
    return parts
