from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Modality = Literal["ct", "mr"]
ModalityArg = Literal["auto", "ct", "mr"]
MRSeries = Literal["auto", "t1_inphase", "t1_outphase", "t2spir"]
ExportFormat = Literal["stl", "obj", "ply", "all"]


@dataclass(slots=True)
class SeriesSelection:
    input_path: Path
    case_root: Path
    dicom_dir: Path
    modality: Modality
    mr_series: str | None = None


@dataclass(slots=True)
class SegmentationResult:
    nifti_path: Path
    segment_dir: Path
    mask_path: Path
    modality: Modality
    task: str
    device: str
    fast: bool
    mr_series: str | None = None


@dataclass(slots=True)
class MeshStats:
    vertex_count: int
    face_count: int
    watertight: bool
    is_volume: bool
    area_mm2: float
    volume_mm3: float | None
    extents_mm: tuple[float, float, float]
    centroid_mm: tuple[float, float, float]
    holes_filled: bool


@dataclass(slots=True)
class RunResult:
    series: SeriesSelection
    segmentation: SegmentationResult
    output_dir: Path
    outputs: dict[str, Path]
    mesh: MeshStats
