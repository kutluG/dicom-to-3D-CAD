from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from scancad.chaos import load_ct_ground_truth, load_mr_ground_truth


def test_load_ct_ground_truth_thresholds_positive_values(tmp_path: Path) -> None:
    ground_dir = tmp_path / "Ground"
    ground_dir.mkdir()
    Image.fromarray(np.array([[0, 255], [1, 0]], dtype=np.uint8)).save(ground_dir / "slice_001.png")
    Image.fromarray(np.array([[0, 0], [5, 5]], dtype=np.uint8)).save(ground_dir / "slice_002.png")

    mask = load_ct_ground_truth(ground_dir)

    assert mask.shape == (2, 2, 2)
    assert mask.dtype == bool
    assert mask[0, 1, 0]
    assert mask[1, 0, 1]


def test_load_mr_ground_truth_uses_liver_range(tmp_path: Path) -> None:
    ground_dir = tmp_path / "Ground"
    ground_dir.mkdir()
    Image.fromarray(np.array([[0, 63], [70, 126]], dtype=np.uint8)).save(ground_dir / "slice_001.png")
    Image.fromarray(np.array([[55, 71], [60, 0]], dtype=np.uint8)).save(ground_dir / "slice_002.png")

    mask = load_mr_ground_truth(ground_dir, organ="liver")

    expected = np.array(
        [
            [[False, True], [True, False]],
            [[True, False], [True, False]],
        ],
        dtype=bool,
    )
    assert mask.shape == expected.shape
    assert np.array_equal(mask, expected)
