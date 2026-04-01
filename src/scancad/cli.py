from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path

from scancad import __version__
from scancad.chaos import (
    dice_score,
    extract_case_from_zip,
    list_cases_in_root,
    list_cases_in_zip,
    load_ground_truth_mask,
    load_prediction_mask,
    parse_case_ids,
    volume_mm3,
)
from scancad.dicom_io import convert_dicom_series_to_nifti, resolve_input_series
from scancad.mesh import mask_to_mesh
from scancad.segment import segment_liver
from scancad.types import ExportFormat, Modality, RunResult


def _to_jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {key: _to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _write_manifest(run_result: RunResult) -> Path:
    manifest_path = run_result.output_dir / "manifest.json"
    manifest = _to_jsonable(run_result)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest_path


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    modality: str = "auto",
    mr_series: str = "auto",
    device: str = "auto",
    fast: bool = False,
    export_format: ExportFormat = "stl",
    max_faces: int | None = None,
    isotropic_spacing_mm: float | None = None,
    smooth_sigma_mm: float = 0.6,
    mesh_smooth_iterations: int = 10,
    quiet: bool = False,
) -> RunResult:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    series = resolve_input_series(input_path, modality=modality, mr_series=mr_series)
    nifti_path = convert_dicom_series_to_nifti(series.dicom_dir, output_dir / "intermediate" / "input.nii.gz")
    segmentation = segment_liver(
        nifti_path,
        output_dir / "segmentations",
        series.modality,
        device=device,
        fast=fast,
        mr_series=series.mr_series,
        quiet=quiet,
    )
    outputs, mesh_stats = mask_to_mesh(
        segmentation.mask_path,
        output_dir,
        export_format=export_format,
        max_faces=max_faces,
        isotropic_spacing_mm=isotropic_spacing_mm,
        smooth_sigma_mm=smooth_sigma_mm,
        mesh_smooth_iterations=mesh_smooth_iterations,
    )
    run_result = RunResult(
        series=series,
        segmentation=segmentation,
        output_dir=output_dir,
        outputs=outputs,
        mesh=mesh_stats,
    )
    _write_manifest(run_result)
    return run_result


def _benchmark_case(
    case_root: Path,
    modality: Modality,
    output_dir: Path,
    *,
    mr_series: str,
    device: str,
    fast: bool,
    max_faces: int | None,
    isotropic_spacing_mm: float | None,
    smooth_sigma_mm: float,
    mesh_smooth_iterations: int,
) -> dict[str, object]:
    run_result = run_pipeline(
        case_root,
        output_dir,
        modality=modality,
        mr_series=mr_series if modality == "mr" else "auto",
        device=device,
        fast=fast,
        export_format="stl",
        max_faces=max_faces,
        isotropic_spacing_mm=isotropic_spacing_mm,
        smooth_sigma_mm=smooth_sigma_mm,
        mesh_smooth_iterations=mesh_smooth_iterations,
        quiet=True,
    )
    prediction, spacing = load_prediction_mask(run_result.segmentation.mask_path)
    ground_truth = load_ground_truth_mask(run_result.series.case_root, modality, run_result.series.mr_series)
    dice = dice_score(prediction, ground_truth)
    pred_volume = volume_mm3(prediction, spacing)
    gt_volume = volume_mm3(ground_truth, spacing)
    return {
        "modality": modality,
        "case_id": run_result.series.case_root.name,
        "mr_series": run_result.series.mr_series,
        "dice": dice,
        "pred_volume_mm3": pred_volume,
        "gt_volume_mm3": gt_volume,
        "abs_volume_diff_mm3": abs(pred_volume - gt_volume),
        "mesh_watertight": run_result.mesh.watertight,
        "mesh_faces": run_result.mesh.face_count,
        "mesh_vertices": run_result.mesh.vertex_count,
        "mesh_extents_mm": list(run_result.mesh.extents_mm),
        "stl_path": str(run_result.outputs["stl"]),
        "manifest_path": str(run_result.output_dir / "manifest.json"),
    }


def _write_metrics(output_dir: Path, records: list[dict[str, object]]) -> None:
    metrics_json = output_dir / "metrics.json"
    with metrics_json.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)

    metrics_csv = output_dir / "metrics.csv"
    headers = [
        "modality",
        "case_id",
        "mr_series",
        "dice",
        "pred_volume_mm3",
        "gt_volume_mm3",
        "abs_volume_diff_mm3",
        "mesh_watertight",
        "mesh_faces",
        "mesh_vertices",
        "mesh_extents_mm",
        "stl_path",
        "manifest_path",
    ]
    with metrics_csv.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(headers) + "\n")
        for record in records:
            row = []
            for header in headers:
                value = record[header]
                if isinstance(value, list):
                    value = "|".join(str(item) for item in value)
                row.append(str(value))
            handle.write(",".join(row) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scancad", description="Autonomous CT/MR DICOM to liver STL pipeline.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run liver segmentation and mesh export for a single input.")
    run_parser.add_argument("--input", required=True, help="DICOM series directory or CHAOS case directory.")
    run_parser.add_argument("--output-dir", required=True, help="Directory where outputs will be written.")
    run_parser.add_argument("--format", choices=["stl", "obj", "ply", "all"], default="stl")
    run_parser.add_argument("--modality", choices=["auto", "ct", "mr"], default="auto")
    run_parser.add_argument("--mr-series", choices=["auto", "t1_inphase", "t1_outphase", "t2spir"], default="auto")
    run_parser.add_argument("--device", default="auto")
    run_parser.add_argument("--fast", action="store_true", default=False)
    run_parser.add_argument("--max-faces", type=int, default=None)
    run_parser.add_argument("--isotropic-spacing-mm", type=float, default=None)
    run_parser.add_argument("--smooth-sigma-mm", type=float, default=0.6)
    run_parser.add_argument("--mesh-smooth-iters", type=int, default=10)
    run_parser.set_defaults(func=cmd_run)

    bench_parser = subparsers.add_parser("benchmark-chaos", help="Benchmark selected CHAOS train cases.")
    source_group = bench_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--train-zip", help="Path to CHAOS_Train_Sets.zip")
    source_group.add_argument("--train-root", help="Path to extracted CHAOS Train_Sets directory")
    bench_parser.add_argument("--output-dir", required=True, help="Directory where benchmark outputs will be written.")
    bench_parser.add_argument("--modality", choices=["ct", "mr", "both"], default="both")
    bench_parser.add_argument("--cases", default=None, help="Comma-separated case IDs. Default: all selected cases.")
    bench_parser.add_argument("--mr-series", choices=["t1_inphase", "t1_outphase", "t2spir"], default="t1_inphase")
    bench_parser.add_argument("--device", default="auto")
    bench_parser.add_argument("--fast", action="store_true", default=False)
    bench_parser.add_argument("--max-faces", type=int, default=None)
    bench_parser.add_argument("--isotropic-spacing-mm", type=float, default=None)
    bench_parser.add_argument("--smooth-sigma-mm", type=float, default=0.6)
    bench_parser.add_argument("--mesh-smooth-iters", type=int, default=10)
    bench_parser.set_defaults(func=cmd_benchmark_chaos)

    return parser


def cmd_run(args: argparse.Namespace) -> int:
    result = run_pipeline(
        args.input,
        args.output_dir,
        modality=args.modality,
        mr_series=args.mr_series,
        device=args.device,
        fast=args.fast,
        export_format=args.format,
        max_faces=args.max_faces,
        isotropic_spacing_mm=args.isotropic_spacing_mm,
        smooth_sigma_mm=args.smooth_sigma_mm,
        mesh_smooth_iterations=args.mesh_smooth_iters,
    )
    summary = {
        "modality": result.series.modality,
        "mr_series": result.series.mr_series,
        "dicom_dir": str(result.series.dicom_dir),
        "mask_path": str(result.segmentation.mask_path),
        "outputs": {name: str(path) for name, path in result.outputs.items()},
        "mesh_watertight": result.mesh.watertight,
        "mesh_faces": result.mesh.face_count,
        "mesh_extents_mm": list(result.mesh.extents_mm),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_benchmark_chaos(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.modality == "both":
        modalities: list[Modality] = ["ct", "mr"]
    else:
        modalities = [args.modality]

    requested_cases = parse_case_ids(args.cases)
    records: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="scancad-chaos-") as temp_dir_name:
        temp_root = Path(temp_dir_name)
        for modality in modalities:
            available_cases = (
                list_cases_in_zip(args.train_zip, modality)
                if args.train_zip
                else list_cases_in_root(args.train_root, modality)
            )
            selected_cases = requested_cases or available_cases
            for case_id in selected_cases:
                if case_id not in available_cases:
                    raise ValueError(f"Case {case_id} is not available for modality {modality}")
                case_root = (
                    extract_case_from_zip(args.train_zip, modality, case_id, temp_root)
                    if args.train_zip
                    else Path(args.train_root).expanduser().resolve() / "Train_Sets" / modality.upper() / case_id
                )
                if not case_root.exists() and args.train_root:
                    alt_root = Path(args.train_root).expanduser().resolve() / modality.upper() / case_id
                    case_root = alt_root if alt_root.exists() else case_root
                case_output_dir = output_dir / modality / case_id
                record = _benchmark_case(
                    case_root,
                    modality,
                    case_output_dir,
                    mr_series=args.mr_series,
                    device=args.device,
                    fast=args.fast,
                    max_faces=args.max_faces,
                    isotropic_spacing_mm=args.isotropic_spacing_mm,
                    smooth_sigma_mm=args.smooth_sigma_mm,
                    mesh_smooth_iterations=args.mesh_smooth_iters,
                )
                records.append(record)

    _write_metrics(output_dir, records)
    print(json.dumps(records, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
