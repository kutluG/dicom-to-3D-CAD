from __future__ import annotations

from pathlib import Path

import pydicom
import SimpleITK as sitk

from scancad.types import MRSeries, Modality, ModalityArg, SeriesSelection

MR_SERIES_PRIORITY: tuple[str, ...] = ("t1_inphase", "t2spir", "t1_outphase")
MR_SERIES_DIRS = {
    "t1_inphase": Path("T1DUAL") / "DICOM_anon" / "InPhase",
    "t1_outphase": Path("T1DUAL") / "DICOM_anon" / "OutPhase",
    "t2spir": Path("T2SPIR") / "DICOM_anon",
}


def _sorted_files(path: Path) -> list[Path]:
    return sorted(child for child in path.iterdir() if child.is_file())


def _contains_dicom_files(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return any(child.is_file() for child in path.iterdir())


def _first_dicom_file(path: Path) -> Path:
    files = _sorted_files(path)
    if not files:
        raise FileNotFoundError(f"No files found in DICOM directory: {path}")
    return files[0]


def read_first_dataset(dicom_dir: Path) -> pydicom.Dataset:
    return pydicom.dcmread(str(_first_dicom_file(dicom_dir)), stop_before_pixels=True)


def infer_modality_from_dicom_dir(dicom_dir: Path) -> Modality:
    modality = str(getattr(read_first_dataset(dicom_dir), "Modality", "")).strip().upper()
    if modality == "CT":
        return "ct"
    if modality == "MR":
        return "mr"
    raise ValueError(f"Unsupported DICOM modality '{modality}' in {dicom_dir}")


def infer_mr_series_from_path(path: Path) -> str | None:
    parts = {part.lower() for part in path.parts}
    if "inphase" in parts:
        return "t1_inphase"
    if "outphase" in parts:
        return "t1_outphase"
    if "t2spir" in parts:
        return "t2spir"
    return None


def _normalize_mr_series(mr_series: MRSeries) -> tuple[str, ...]:
    if mr_series == "auto":
        return MR_SERIES_PRIORITY
    return (mr_series,)


def _resolve_case_root_from_selected_dir(selected_dir: Path, fallback: Path) -> Path:
    parts = list(selected_dir.parts)
    for marker in ("CT", "MR"):
        if marker in parts:
            idx = parts.index(marker)
            if idx + 1 < len(parts):
                return Path(*parts[: idx + 2])
    return fallback


def resolve_input_series(
    input_path: str | Path,
    modality: ModalityArg = "auto",
    mr_series: MRSeries = "auto",
) -> SeriesSelection:
    path = Path(input_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"Input path must be a directory: {path}")

    if _contains_dicom_files(path):
        inferred_modality = infer_modality_from_dicom_dir(path)
        if modality != "auto" and modality != inferred_modality:
            raise ValueError(f"Requested modality '{modality}' does not match DICOM series '{inferred_modality}'")
        inferred_mr_series = infer_mr_series_from_path(path) if inferred_modality == "mr" else None
        if inferred_modality == "mr" and mr_series != "auto" and inferred_mr_series and inferred_mr_series != mr_series:
            raise ValueError(f"Requested MR series '{mr_series}' does not match input directory '{path}'")
        return SeriesSelection(
            input_path=path,
            case_root=_resolve_case_root_from_selected_dir(path, path),
            dicom_dir=path,
            modality=inferred_modality,
            mr_series=inferred_mr_series,
        )

    ct_candidate = path / "DICOM_anon"
    if modality in ("auto", "ct") and _contains_dicom_files(ct_candidate):
        inferred_modality = infer_modality_from_dicom_dir(ct_candidate)
        if inferred_modality != "ct":
            raise ValueError(f"Expected CT series at {ct_candidate}, found {inferred_modality}")
        return SeriesSelection(
            input_path=path,
            case_root=path,
            dicom_dir=ct_candidate,
            modality="ct",
            mr_series=None,
        )

    candidate_names = _normalize_mr_series(mr_series)
    for candidate_name in candidate_names:
        direct_candidate = path / MR_SERIES_DIRS[candidate_name]
        if _contains_dicom_files(direct_candidate):
            inferred_modality = infer_modality_from_dicom_dir(direct_candidate)
            if modality not in ("auto", "mr"):
                raise ValueError(f"Requested modality '{modality}' does not match MR case '{path}'")
            if inferred_modality != "mr":
                raise ValueError(f"Expected MR series at {direct_candidate}, found {inferred_modality}")
            return SeriesSelection(
                input_path=path,
                case_root=path,
                dicom_dir=direct_candidate,
                modality="mr",
                mr_series=candidate_name,
            )

    direct_t1_in = path / "InPhase"
    direct_t1_out = path / "OutPhase"
    if modality in ("auto", "mr"):
        if mr_series in ("auto", "t1_inphase") and _contains_dicom_files(direct_t1_in):
            return SeriesSelection(path, path, direct_t1_in, "mr", "t1_inphase")
        if mr_series in ("auto", "t1_outphase") and _contains_dicom_files(direct_t1_out):
            return SeriesSelection(path, path, direct_t1_out, "mr", "t1_outphase")

    raise ValueError(f"Could not resolve a supported DICOM series from input: {path}")


def convert_dicom_series_to_nifti(dicom_dir: str | Path, output_path: str | Path) -> Path:
    dicom_dir = Path(dicom_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reader = sitk.ImageSeriesReader()
    series_files = reader.GetGDCMSeriesFileNames(str(dicom_dir))
    if not series_files:
        raise FileNotFoundError(f"No DICOM slices found in: {dicom_dir}")
    reader.SetFileNames(series_files)
    image = reader.Execute()
    sitk.WriteImage(image, str(output_path))
    return output_path
