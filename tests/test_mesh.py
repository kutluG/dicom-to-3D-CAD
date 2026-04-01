from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from scancad.mesh import mask_to_mesh


def test_mask_to_mesh_exports_watertight_stl_and_uses_affine_scale(tmp_path: Path) -> None:
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:5, 2:6, 1:6] = 1
    affine = np.array(
        [
            [2.0, 0.0, 0.0, 10.0],
            [0.0, 3.0, 0.0, 20.0],
            [0.0, 0.0, 4.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(mask, affine), str(mask_path))

    outputs, stats = mask_to_mesh(mask_path, tmp_path / "out", export_format="stl")

    assert outputs["stl"].exists()
    assert stats.watertight is True
    assert stats.face_count > 0
    assert stats.vertex_count > 0
    assert np.allclose(stats.extents_mm, (6.0, 12.0, 20.0), atol=1.5)
