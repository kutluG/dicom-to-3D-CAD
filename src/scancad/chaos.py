from __future__ import annotations

import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from scancad.types import Modality

MR_LABEL_RANGES = {
    "liver": (55, 70),
    "kidney_right": (110, 135),
    "kidney_left": (175, 200),
    "spleen": (240, 255),
}


def normalize_train_root(train_root: str | Path) -> Path:
    root = Path(train_root).expanduser().resolve()
    return root / "Train_Sets" if (root / "Train_Sets").exists() else root


def parse_case_ids(case_text: str | None) -> list[str] | None:
    if not case_text:
        return None
    values = [value.strip() for value in case_text.split(",") if value.strip()]
    return values or None


def list_cases_in_root(train_root: str | Path, modality: Modality) -> list[str]:
    base = normalize_train_root(train_root) / modality.upper()
    if not base.exists():
        raise FileNotFoundError(f"Missing CHAOS {modality.upper()} directory: {base}")
    return sorted(child.name for child in base.iterdir() if child.is_dir())


def list_cases_in_zip(train_zip: str | Path, modality: Modality) -> list[str]:
    with zipfile.ZipFile(train_zip) as archive:
        prefix = f"Train_Sets/{modality.upper()}/"
        case_ids = {
            parts[2]
            for name in archive.namelist()
            if name.startswith(prefix)
            for parts in [name.split("/")]
            if len(parts) > 3 and parts[2]
        }
    return sorted(case_ids)


def extract_case_from_zip(train_zip: str | Path, modality: Modality, case_id: str, dest_root: str | Path) -> Path:
    dest_root = Path(dest_root)
    prefix = f"Train_Sets/{modality.upper()}/{case_id}/"
    with zipfile.ZipFile(train_zip) as archive:
        members = [name for name in archive.namelist() if name.startswith(prefix)]
        if not members:
            raise FileNotFoundError(f"Case {modality.upper()}/{case_id} not found in {train_zip}")
        archive.extractall(path=dest_root, members=members)
    return dest_root / "Train_Sets" / modality.upper() / case_id


def _sorted_pngs(ground_dir: Path) -> list[Path]:
    files = sorted(ground_dir.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No PNG ground-truth slices found in: {ground_dir}")
    return files


def _read_png_array(path_or_bytes: Path | bytes) -> np.ndarray:
    if isinstance(path_or_bytes, Path):
        image = Image.open(path_or_bytes)
    else:
        image = Image.open(BytesIO(path_or_bytes))
    return np.asarray(image)


def load_ct_ground_truth(ground_dir: str | Path) -> np.ndarray:
    slices = [_read_png_array(path) > 0 for path in _sorted_pngs(Path(ground_dir))]
    # CHAOS CT PNG labels are ordered opposite to the DICOM slice stack.
    return np.stack(list(reversed(slices)), axis=0).astype(bool)


def load_mr_ground_truth(ground_dir: str | Path, organ: str = "liver") -> np.ndarray:
    lower, upper = MR_LABEL_RANGES[organ]
    slices = []
    for path in _sorted_pngs(Path(ground_dir)):
        array = _read_png_array(path)
        slices.append((array >= lower) & (array <= upper))
    return np.stack(slices, axis=0).astype(bool)


def resolve_ground_dir(case_root: str | Path, modality: Modality, mr_series: str | None = None) -> Path:
    case_root = Path(case_root)
    if modality == "ct":
        return case_root / "Ground"
    if mr_series in ("t1_inphase", "t1_outphase"):
        return case_root / "T1DUAL" / "Ground"
    return case_root / "T2SPIR" / "Ground"


def load_ground_truth_mask(case_root: str | Path, modality: Modality, mr_series: str | None = None) -> np.ndarray:
    ground_dir = resolve_ground_dir(case_root, modality, mr_series)
    if modality == "ct":
        return load_ct_ground_truth(ground_dir)
    return load_mr_ground_truth(ground_dir, organ="liver")


def load_prediction_mask(mask_path: str | Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    image = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(image) > 0
    spacing = tuple(float(value) for value in image.GetSpacing())
    return mask.astype(bool), spacing


def dice_score(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    if prediction.shape != ground_truth.shape:
        raise ValueError(f"Prediction shape {prediction.shape} does not match ground truth {ground_truth.shape}")
    pred_sum = int(prediction.sum())
    gt_sum = int(ground_truth.sum())
    if pred_sum == 0 and gt_sum == 0:
        return 1.0
    intersection = int(np.logical_and(prediction, ground_truth).sum())
    return (2.0 * intersection) / (pred_sum + gt_sum)


def volume_mm3(mask: np.ndarray, spacing: tuple[float, float, float]) -> float:
    voxel_volume = spacing[0] * spacing[1] * spacing[2]
    return float(mask.sum() * voxel_volume)
