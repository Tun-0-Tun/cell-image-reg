from __future__ import annotations

import numpy as np
import pytest

from cellreg import sequences


@pytest.fixture(scope="session")
def disk_mask() -> np.ndarray:
    """A smooth synthetic nucleus: a disc, big enough for a 100-point contour."""
    height, width = 80, 90
    yy, xx = np.mgrid[0:height, 0:width]
    return ((xx - 45) ** 2 + (yy - 40) ** 2) < 26**2


@pytest.fixture(scope="session")
def ellipse_mask() -> np.ndarray:
    """The same nucleus, deformed: the second frame of a synthetic pair."""
    height, width = 80, 90
    yy, xx = np.mgrid[0:height, 0:width]
    return ((xx - 46) / 28.0) ** 2 + ((yy - 40) / 24.0) ** 2 < 1.0


@pytest.fixture(scope="session")
def has_data() -> bool:
    return all(seq.exists() for seq in sequences.SEQUENCES)


@pytest.fixture(autouse=True)
def _skip_without_data(request, has_data):
    if request.node.get_closest_marker("needs_data") and not has_data:
        pytest.skip("data/raw is empty; run scripts/import_legacy_data.py")


@pytest.fixture(autouse=True)
def _skip_without_torch(request):
    if request.node.get_closest_marker("needs_torch"):
        pytest.importorskip("torch")
        pytest.importorskip("neuralop")
