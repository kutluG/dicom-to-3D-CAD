# ScanCAD

Autonomous CT/MR DICOM to liver STL pipeline.

This project takes a CT or MR DICOM series, runs automatic liver segmentation, and exports a watertight 3D mesh that can be imported into Blender or other CAD/mesh tools.

Current scope:

- Target anatomy: liver
- Input modalities: CT and MR
- Output formats: STL, OBJ, PLY
- Validation dataset support: CHAOS

## What It Does

Pipeline steps:

1. Resolve the input DICOM series from a case folder or series folder
2. Convert DICOM to NIfTI with SimpleITK
3. Run TotalSegmentator for liver segmentation
4. Convert the segmentation mask to a smoother mesh
5. Repair the mesh and export it
6. Optionally benchmark against CHAOS ground truth

The mesh generation stage includes:

- mask cropping
- signed-distance field generation
- optional isotropic remeshing
- scalar smoothing
- Taubin mesh smoothing
- watertight repair

## Requirements

- Python 3.10+
- Windows was used during development, but the code is standard Python
- Installed Python packages from `pyproject.toml`
- TotalSegmentator model weights will be downloaded on first run

## Installation

From the project root:

```powershell
cd C:\Users\kutlu\OneDrive\Desktop\scann
python -m pip install -e .
```

If you do not want editable install:

```powershell
python -m pip install .
```

You can also run directly from source:

```powershell
$env:PYTHONPATH='src'
python -m scancad --help
```

## Input Formats

You can pass either a case folder or a direct DICOM series folder.

Supported CT inputs:

- `...\CT\11`
- `...\CT\11\DICOM_anon`

Supported MR inputs:

- `...\MR\11`
- `...\MR\11\T1DUAL\DICOM_anon\InPhase`
- `...\MR\11\T1DUAL\DICOM_anon\OutPhase`
- `...\MR\11\T2SPIR\DICOM_anon`

MR auto-series priority:

1. `T1DUAL/InPhase`
2. `T2SPIR`
3. `T1DUAL/OutPhase`

## Single Run

CT example:

```powershell
$env:PYTHONPATH='src'
python -m scancad run `
  --input "C:\Users\kutlu\OneDrive\Desktop\scan-to-cad\Test_Sets\CT\11" `
  --output-dir ".\out\ct11"
```

MR example:

```powershell
$env:PYTHONPATH='src'
python -m scancad run `
  --input "C:\Users\kutlu\OneDrive\Desktop\scan-to-cad\Test_Sets\MR\11" `
  --output-dir ".\out\mr11" `
  --modality mr `
  --mr-series t1_inphase
```

Smoother mesh example:

```powershell
$env:PYTHONPATH='src'
python -m scancad run `
  --input "C:\Users\kutlu\OneDrive\Desktop\scan-to-cad\Test_Sets\CT\11" `
  --output-dir ".\out\ct11_smooth" `
  --smooth-sigma-mm 0.6 `
  --mesh-smooth-iters 10
```

Higher smoothing example:

```powershell
$env:PYTHONPATH='src'
python -m scancad run `
  --input "C:\Users\kutlu\OneDrive\Desktop\scan-to-cad\Test_Sets\CT\11" `
  --output-dir ".\out\ct11_smoother" `
  --smooth-sigma-mm 0.8 `
  --mesh-smooth-iters 15
```

## CLI Reference

Top-level commands:

- `scancad run`
- `scancad benchmark-chaos`

### `run`

```text
scancad run --input <path> --output-dir <dir>
            [--format stl|obj|ply|all]
            [--modality auto|ct|mr]
            [--mr-series auto|t1_inphase|t1_outphase|t2spir]
            [--device auto|cpu|gpu|mps]
            [--fast]
            [--max-faces N]
            [--isotropic-spacing-mm MM]
            [--smooth-sigma-mm MM]
            [--mesh-smooth-iters N]
```

Important options:

- `--format`: output file format, default `stl`
- `--device`: `auto` selects GPU if available, otherwise CPU
- `--fast`: lower-resolution TotalSegmentator inference
- `--max-faces`: decimate after repair
- `--isotropic-spacing-mm`: target voxel spacing for smoother mesh extraction
- `--smooth-sigma-mm`: scalar field smoothing strength
- `--mesh-smooth-iters`: Taubin smoothing iterations after meshing

### `benchmark-chaos`

Zip-based benchmark:

```powershell
$env:PYTHONPATH='src'
python -m scancad benchmark-chaos `
  --train-zip "C:\Users\kutlu\OneDrive\Desktop\scan-to-cad\CHAOS_Train_Sets.zip" `
  --output-dir ".\out\bench" `
  --modality both `
  --cases 1
```

Extracted-root benchmark:

```powershell
$env:PYTHONPATH='src'
python -m scancad benchmark-chaos `
  --train-root "C:\path\to\Train_Sets" `
  --output-dir ".\out\bench" `
  --modality ct
```

CHAOS metric rules used by this project:

- CT liver ground truth: `pixel > 0`
- MR liver ground truth: `55 <= pixel <= 70`

Generated benchmark files:

- `metrics.json`
- `metrics.csv`
- per-case STL outputs
- per-case `manifest.json`

## Output Structure

A typical `run` output folder contains:

```text
out/
  ct11/
    liver.stl
    manifest.json
    intermediate/
      input.nii.gz
    segmentations/
      liver.nii.gz
```

`manifest.json` includes:

- resolved input path
- modality and MR series
- segmentation task and device
- mesh statistics
- output file paths

## Blender Notes

If Blender imports the STL but you do not see anything:

1. Select the object in the Outliner
2. Press `Numpad .` or use `View > Frame Selected`
3. Open the `N` panel
4. Set `Location` to `0, 0, 0`
5. If needed, try `Scale = 0.001`

For nicer viewport shading:

- `Right Click > Shade Smooth`

Important:

- STL does not store unit metadata
- exported meshes may still reflect medical world coordinates

## Troubleshooting

### First run is slow

TotalSegmentator downloads model weights the first time it runs. Later runs are much faster.

### Mesh looks blocky or pixellated

Increase smoothing:

- `--smooth-sigma-mm 0.8`
- `--mesh-smooth-iters 15`

If the source spacing is highly anisotropic, also try:

- `--isotropic-spacing-mm 1.0`

Tradeoff:

- more smoothing gives a cleaner surface
- too much smoothing can reduce anatomical fidelity

### STL imports but looks far away in Blender

This is usually a viewport framing or unit issue, not an empty mesh.

### Benchmark Dice looks wrong for CT

This project already compensates for CHAOS CT label slice ordering by reversing the PNG stack before comparison.

## Project Layout

```text
src/scancad/
  cli.py
  dicom_io.py
  segment.py
  mesh.py
  chaos.py
  types.py

tests/
```

## Development

Run tests:

```powershell
pytest -q
```

Show CLI help:

```powershell
$env:PYTHONPATH='src'
python -m scancad --help
```

## Status

Implemented and verified:

- CT single-case run
- MR single-case run
- CHAOS smoke benchmark
- automated tests

Current limitation:

- v1 targets liver only
- output is mesh/STL, not B-Rep or STEP
