from __future__ import annotations

from pathlib import Path

from scancad.types import Modality, SegmentationResult


def _get_totalsegmentator():
    from totalsegmentator.python_api import totalsegmentator

    return totalsegmentator


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "gpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def select_task(modality: Modality) -> str:
    return "total" if modality == "ct" else "total_mr"


def segment_liver(
    nifti_path: str | Path,
    output_dir: str | Path,
    modality: Modality,
    *,
    device: str = "auto",
    fast: bool = False,
    mr_series: str | None = None,
    quiet: bool = False,
) -> SegmentationResult:
    nifti_path = Path(nifti_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = resolve_device(device)
    task = select_task(modality)
    totalsegmentator = _get_totalsegmentator()
    totalsegmentator(
        input=nifti_path,
        output=output_dir,
        ml=False,
        fast=fast,
        task=task,
        roi_subset=["liver"],
        device=resolved_device,
        quiet=quiet,
    )

    mask_path = output_dir / "liver.nii.gz"
    if not mask_path.exists():
        raise FileNotFoundError(f"TotalSegmentator did not produce expected output: {mask_path}")

    return SegmentationResult(
        nifti_path=nifti_path,
        segment_dir=output_dir,
        mask_path=mask_path,
        modality=modality,
        task=task,
        device=resolved_device,
        fast=fast,
        mr_series=mr_series,
    )
