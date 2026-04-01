from __future__ import annotations

from pathlib import Path

from scancad.dicom_io import resolve_input_series

from helpers import create_test_dicom


def test_resolve_ct_case_root(tmp_path: Path) -> None:
    case_root = tmp_path / "CT" / "1"
    dicom_dir = case_root / "DICOM_anon"
    create_test_dicom(dicom_dir, modality="CT")

    selection = resolve_input_series(case_root, modality="auto", mr_series="auto")

    assert selection.modality == "ct"
    assert selection.dicom_dir == dicom_dir.resolve()
    assert selection.case_root == case_root.resolve()
    assert selection.mr_series is None


def test_resolve_mr_auto_prefers_inphase(tmp_path: Path) -> None:
    case_root = tmp_path / "MR" / "1"
    create_test_dicom(case_root / "T1DUAL" / "DICOM_anon" / "InPhase", modality="MR", filename="a.dcm")
    create_test_dicom(case_root / "T2SPIR" / "DICOM_anon", modality="MR", filename="b.dcm")

    selection = resolve_input_series(case_root, modality="auto", mr_series="auto")

    assert selection.modality == "mr"
    assert selection.mr_series == "t1_inphase"
    assert selection.dicom_dir.name == "InPhase"


def test_resolve_mr_override_t2spir(tmp_path: Path) -> None:
    case_root = tmp_path / "MR" / "1"
    create_test_dicom(case_root / "T1DUAL" / "DICOM_anon" / "InPhase", modality="MR", filename="a.dcm")
    t2_dir = case_root / "T2SPIR" / "DICOM_anon"
    create_test_dicom(t2_dir, modality="MR", filename="b.dcm")

    selection = resolve_input_series(case_root, modality="mr", mr_series="t2spir")

    assert selection.modality == "mr"
    assert selection.mr_series == "t2spir"
    assert selection.dicom_dir == t2_dir.resolve()
