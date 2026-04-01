from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from scancad.cli import main

from helpers import create_test_dicom


def _write_mask(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:5, 2:5, 2:5] = 1
    nib.save(nib.Nifti1Image(mask, np.eye(4)), str(path))


def test_cli_run_writes_manifest_and_stl(monkeypatch, tmp_path: Path) -> None:
    case_root = tmp_path / "CT" / "1"
    create_test_dicom(case_root / "DICOM_anon", modality="CT")

    def fake_convert(dicom_dir, output_path):
        _write_mask(Path(output_path))
        return Path(output_path)

    def fake_segment(nifti_path, output_dir, modality, **kwargs):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        mask_path = output_dir / "liver.nii.gz"
        _write_mask(mask_path)
        from scancad.types import SegmentationResult

        return SegmentationResult(
            nifti_path=Path(nifti_path),
            segment_dir=output_dir,
            mask_path=mask_path,
            modality=modality,
            task="total",
            device="cpu",
            fast=False,
            mr_series=None,
        )

    monkeypatch.setattr("scancad.cli.convert_dicom_series_to_nifti", fake_convert)
    monkeypatch.setattr("scancad.cli.segment_liver", fake_segment)

    output_dir = tmp_path / "output"
    exit_code = main(
        [
            "run",
            "--input",
            str(case_root),
            "--output-dir",
            str(output_dir),
            "--device",
            "cpu",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "liver.stl").exists()
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["series"]["modality"] == "ct"
    assert "stl" in manifest["outputs"]
