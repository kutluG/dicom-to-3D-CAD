from __future__ import annotations

from pathlib import Path

import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset


def create_test_dicom(directory: Path, modality: str = "CT", filename: str = "slice001.dcm") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.generate_uid()
    meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    meta.ImplementationClassUID = pydicom.uid.generate_uid()

    dataset = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    dataset.Modality = modality
    dataset.PatientName = "Test^Patient"
    dataset.PatientID = "12345"
    dataset.Rows = 2
    dataset.Columns = 2
    dataset.InstanceNumber = 1
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.PixelSpacing = [1.0, 1.0]
    dataset.SliceThickness = 1.0
    dataset.ImagePositionPatient = [0.0, 0.0, 0.0]
    dataset.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    dataset.PixelData = b"\x00\x00" * 4
    dataset.save_as(path, write_like_original=False)
    return path
