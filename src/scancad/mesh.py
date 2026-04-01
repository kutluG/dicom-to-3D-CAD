from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

from scancad.types import ExportFormat, MeshStats


def _normalize_export_format(export_format: ExportFormat) -> tuple[str, ...]:
    if export_format == "all":
        return ("stl", "obj", "ply")
    return (export_format,)


def _largest_component(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    components = mesh.split(only_watertight=False)
    if not components:
        return mesh
    return max(components, key=lambda item: len(item.faces))


def _mesh_stats(mesh: trimesh.Trimesh, holes_filled: bool) -> MeshStats:
    extents = tuple(float(value) for value in mesh.extents.tolist())
    centroid = tuple(float(value) for value in mesh.centroid.tolist())
    volume = float(abs(mesh.volume)) if np.isfinite(mesh.volume) else None
    return MeshStats(
        vertex_count=int(len(mesh.vertices)),
        face_count=int(len(mesh.faces)),
        watertight=bool(mesh.is_watertight),
        is_volume=bool(mesh.is_volume),
        area_mm2=float(mesh.area),
        volume_mm3=volume,
        extents_mm=extents,
        centroid_mm=centroid,
        holes_filled=holes_filled,
    )


def _crop_to_mask(data: np.ndarray, affine: np.ndarray, pad: int = 2) -> tuple[np.ndarray, np.ndarray]:
    coords = np.argwhere(data > 0)
    if coords.size == 0:
        raise ValueError("Mask is empty after loading.")
    mins = np.maximum(coords.min(axis=0) - pad, 0)
    maxs = np.minimum(coords.max(axis=0) + pad + 1, data.shape)
    cropped = data[mins[0] : maxs[0], mins[1] : maxs[1], mins[2] : maxs[2]]
    cropped_affine = affine.copy()
    cropped_affine[:3, 3] = nib.affines.apply_affine(affine, mins)
    return cropped, cropped_affine


def _build_smoothed_scalar_field(
    mask: np.ndarray,
    affine: np.ndarray,
    spacing: tuple[float, float, float],
    isotropic_spacing_mm: float | None,
    smooth_sigma_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    cropped_mask, cropped_affine = _crop_to_mask(mask.astype(bool), affine)
    inside = ndimage.distance_transform_edt(cropped_mask, sampling=spacing)
    outside = ndimage.distance_transform_edt(~cropped_mask, sampling=spacing)
    scalar = inside - outside

    if smooth_sigma_mm > 0:
        sigma_vox = [smooth_sigma_mm / max(axis_spacing, 1e-6) for axis_spacing in spacing]
        scalar = ndimage.gaussian_filter(scalar, sigma=sigma_vox, mode="nearest")

    target_spacing = isotropic_spacing_mm if isotropic_spacing_mm is not None else min(spacing)
    zoom_factors = [axis_spacing / target_spacing for axis_spacing in spacing]

    if not np.allclose(zoom_factors, (1.0, 1.0, 1.0), atol=1e-3):
        scalar = ndimage.zoom(scalar, zoom=zoom_factors, order=1)
        resampled_affine = cropped_affine.copy()
        resampled_affine[:3, :3] = cropped_affine[:3, :3] @ np.diag([1.0 / factor for factor in zoom_factors])
    else:
        resampled_affine = cropped_affine

    return scalar, resampled_affine


def _repair_with_pymeshfix(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    try:
        from pymeshfix import MeshFix
    except ImportError:
        return mesh

    try:
        repair = MeshFix(mesh.vertices.copy(), mesh.faces.copy())
        repair.repair(verbose=False, joincomp=True, remove_smallest_components=False)
        repaired = trimesh.Trimesh(vertices=repair.v, faces=repair.f, process=False)
        repaired.process(validate=True)
        repaired.merge_vertices()
        repaired.remove_unreferenced_vertices()
        repaired.fix_normals()
        return repaired
    except Exception:
        return mesh


def _smooth_mesh(mesh: trimesh.Trimesh, iterations: int) -> trimesh.Trimesh:
    if iterations <= 0:
        return mesh
    try:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=iterations)
        mesh.fix_normals()
    except Exception:
        pass
    return mesh


def mask_to_mesh(
    mask_nifti_path: str | Path,
    output_dir: str | Path,
    *,
    export_format: ExportFormat = "stl",
    max_faces: int | None = None,
    isotropic_spacing_mm: float | None = None,
    smooth_sigma_mm: float = 0.6,
    mesh_smooth_iterations: int = 10,
) -> tuple[dict[str, Path], MeshStats]:
    mask_nifti_path = Path(mask_nifti_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = nib.load(str(mask_nifti_path))
    mask = image.get_fdata() > 0
    if not np.any(mask):
        raise ValueError(f"Mask is empty: {mask_nifti_path}")
    spacing = tuple(float(value) for value in image.header.get_zooms()[:3])

    scalar_field, scalar_affine = _build_smoothed_scalar_field(
        mask=mask,
        affine=image.affine,
        spacing=spacing,
        isotropic_spacing_mm=isotropic_spacing_mm,
        smooth_sigma_mm=smooth_sigma_mm,
    )

    verts, faces, _, _ = marching_cubes(scalar_field, level=0.0)
    world_verts = nib.affines.apply_affine(scalar_affine, verts)

    mesh = trimesh.Trimesh(vertices=world_verts, faces=faces, process=False)
    mesh = _largest_component(mesh)
    mesh.process(validate=True)
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    mesh = _smooth_mesh(mesh, mesh_smooth_iterations)
    holes_filled = bool(mesh.fill_holes())
    if not mesh.is_watertight:
        repaired = _repair_with_pymeshfix(mesh)
        if repaired.is_watertight:
            mesh = repaired
            holes_filled = True

    if max_faces is not None and len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
        mesh.fix_normals()

    outputs: dict[str, Path] = {}
    for fmt in _normalize_export_format(export_format):
        output_path = output_dir / f"liver.{fmt}"
        mesh.export(output_path)
        outputs[fmt] = output_path

    return outputs, _mesh_stats(mesh, holes_filled)
