from __future__ import annotations

import numpy as np
import pytest

from cellreg.data.pairs import enumerate_pairs
from cellreg.data.splits import make_split
from cellreg.models import MODELS, build_model, count_parameters


class _FakeStore:
    """Just enough of a PairStore for the split logic."""

    def __init__(self, pairs):
        self.index = np.asarray(pairs)

    def __len__(self):
        return len(self.index)


def _stores():
    return {
        "A": _FakeStore(enumerate_pairs(12)),
        "B": _FakeStore(enumerate_pairs(10)),
    }


def test_enumerate_pairs_counts_combinations():
    assert len(enumerate_pairs(10)) == 45
    assert all(i < j for i, j in enumerate_pairs(10))


def test_enumerate_pairs_stride_and_cap():
    assert len(enumerate_pairs(20, stride=5)) == 6  # frames 0,5,10,15
    capped = enumerate_pairs(20, max_pairs=17)
    assert len(capped) == 17
    assert len(set(capped)) == 17  # the cap must not duplicate pairs


def test_random_split_partitions_every_pair_exactly_once():
    stores = _stores()
    split = make_split(stores, "random", seed=0)
    for source, store in stores.items():
        assigned = np.concatenate([split.parts[p][source] for p in ("train", "val", "test")])
        assert sorted(assigned.tolist()) == list(range(len(store)))


def test_random_split_leaks_frames_between_parts():
    """The published split shares frames across parts; this documents it."""
    stores = _stores()
    split = make_split(stores, "random", seed=0)
    train_frames = {int(f) for k in split.parts["train"]["A"] for f in stores["A"].index[k]}
    test_frames = {int(f) for k in split.parts["test"]["A"] for f in stores["A"].index[k]}
    assert train_frames & test_frames


def test_frame_disjoint_split_shares_no_frame():
    stores = _stores()
    split = make_split(stores, "frame_disjoint", seed=0)
    frames = {
        part: {int(f) for k in split.parts[part]["A"] for f in stores["A"].index[k]}
        for part in ("train", "val", "test")
    }
    assert not frames["train"] & frames["test"]
    assert not frames["train"] & frames["val"]
    assert not frames["val"] & frames["test"]


def test_loso_puts_the_held_out_sequence_entirely_in_test():
    stores = _stores()
    split = make_split(stores, "loso", seed=0, held_out="B")
    assert len(split.parts["test"]["B"]) == len(stores["B"])
    assert "B" not in split.parts["train"]
    assert "B" not in split.parts["val"]
    assert set(split.parts["train"]) == {"A"}


def test_loso_requires_a_held_out_sequence():
    with pytest.raises(ValueError, match="held_out"):
        make_split(_stores(), "loso", seed=0)


def test_split_round_trips_through_json():
    from cellreg.data.splits import Split

    split = make_split(_stores(), "random", seed=3)
    restored = Split.from_json(split.to_json())
    assert restored.scheme == split.scheme
    assert restored.counts() == split.counts()
    assert np.array_equal(restored.parts["train"]["A"], split.parts["train"]["A"])


@pytest.mark.needs_torch
@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_model_builds_and_maps_channels_correctly(name):
    import torch

    spec = MODELS[name]
    model = build_model(name)
    x = torch.randn(1, spec.in_channels, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 2, 64, 64)
    assert count_parameters(model) > 0


@pytest.mark.needs_torch
def test_published_parameter_counts():
    """The counts quoted in the paper's architecture table."""
    expected = {
        "fno_small": 1.5,
        "fno_large": 4.2,
        "fno_intensity_small": 1.5,
        "fno_intensity_large": 6.3,
        "uno": 14.4,
    }
    for name, millions in expected.items():
        actual = count_parameters(build_model(name)) / 1e6
        assert actual == pytest.approx(millions, abs=0.15), name


@pytest.mark.needs_torch
def test_intensity_models_carry_a_nonzero_gamma():
    assert MODELS["fno_intensity_small"].gamma > 0
    assert MODELS["fno_intensity_large"].gamma > 0
    assert MODELS["fno_small"].gamma == 0
    assert MODELS["uno"].gamma == 0


@pytest.mark.needs_torch
def test_warp_image_recovers_a_known_shift():
    import torch

    from cellreg.training import warp_image

    image = torch.zeros(1, 16, 16)
    image[0, 8, 8] = 1.0
    displacement = torch.zeros(1, 2, 16, 16)
    displacement[:, 0] = 2.0  # sample two pixels to the right
    warped = warp_image(image, displacement)
    assert warped[0, 8, 6] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.needs_torch
def test_intensity_loss_ignores_affine_brightness_changes():
    import torch

    from cellreg.training import intensity_loss

    reference = torch.rand(2, 12, 12)
    scaled = 3.0 * reference + 0.4
    assert float(intensity_loss(scaled, reference)) == pytest.approx(0.0, abs=1e-6)
    assert float(intensity_loss(torch.rand(2, 12, 12), reference)) > 0
