from __future__ import annotations

from pathlib import Path

import SimpleITK as sitk

from scancad.segment import resolve_device, segment_liver


def _write_binary_mask(path: Path) -> None:
    image = sitk.Image([4, 4, 4], sitk.sitkUInt8)
    image[1:3, 1:3, 1:3] = 1
    sitk.WriteImage(image, str(path))


def test_resolve_device_auto_returns_supported_value() -> None:
    assert resolve_device("auto") in {"cpu", "gpu", "mps"}


def test_segment_liver_uses_expected_task_and_output(monkeypatch, tmp_path: Path) -> None:
    calls = []

    def fake_totalsegmentator(**kwargs):
        calls.append(kwargs)
        output_dir = Path(kwargs["output"])
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_binary_mask(output_dir / "liver.nii.gz")

    monkeypatch.setattr("scancad.segment._get_totalsegmentator", lambda: fake_totalsegmentator)

    nifti_path = tmp_path / "input.nii.gz"
    _write_binary_mask(nifti_path)
    result = segment_liver(nifti_path, tmp_path / "out", "ct", device="cpu", fast=True)

    assert result.task == "total"
    assert result.mask_path.exists()
    assert calls[0]["ml"] is False
    assert calls[0]["roi_subset"] == ["liver"]
    assert calls[0]["device"] == "cpu"
    assert calls[0]["fast"] is True


def test_segment_liver_raises_when_output_is_missing(monkeypatch, tmp_path: Path) -> None:
    def fake_totalsegmentator(**kwargs):
        Path(kwargs["output"]).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("scancad.segment._get_totalsegmentator", lambda: fake_totalsegmentator)
    nifti_path = tmp_path / "input.nii.gz"
    _write_binary_mask(nifti_path)

    try:
        segment_liver(nifti_path, tmp_path / "out", "mr", device="cpu")
    except FileNotFoundError as exc:
        assert "liver.nii.gz" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError for missing liver.nii.gz")
