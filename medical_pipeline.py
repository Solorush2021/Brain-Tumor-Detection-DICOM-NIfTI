# Copyright (c) 2026 Vipul Kumar (Solorush2021)
# Licensed under the Apache License, Version 2.0 (the "License");
# author: Vipul Kumar (Solorush2021)

import os
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import nibabel as nib

def create_synthetic_dicom(output_path="sample_tumor_scan.dcm", patient_name="Anonymous^Patient", is_tumor=True):
    """
    Creates a valid medical DICOM (.dcm) file with patient headers and synthetic MRI pixel data.
    """
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.4'  # MR Image Storage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(output_path, {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientName = patient_name
    ds.PatientID = "PX-2026-9901"
    ds.Modality = "MR"
    ds.StudyDescription = "Brain MRI Tumorous Scan" if is_tumor else "Brain MRI Normal Scan"
    ds.SeriesDescription = "Axial T2-FLAIR"
    ds.SliceThickness = "5.0"
    ds.PixelSpacing = ["0.9375", "0.9375"]

    # Generate 240x240 synthetic image
    img = np.zeros((240, 240), dtype=np.uint16)
    y, x = np.ogrid[:240, :240]
    mask = ((x - 120)**2 / 80**2 + (y - 120)**2 / 90**2) <= 1
    img[mask] = 800

    if is_tumor:
        tumor_mask = ((x - 140)**2 / 20**2 + (y - 100)**2 / 20**2) <= 1
        img[tumor_mask] = 2200

    ds.Rows = 240
    ds.Columns = 240
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = img.tobytes()

    ds.save_as(output_path)
    print(f"Generated DICOM file: {output_path}")

def convert_dicom_to_nifti(dicom_path, nifti_output_path="sample_brain_volume.nii.gz"):
    """
    Converts DICOM slice/volume to NIfTI (.nii.gz) research format.
    """
    dcm = pydicom.dcmread(dicom_path)
    pixel_array = dcm.pixel_array
    
    # Expand to 3D volume (240, 240, 1)
    volume_3d = np.expand_dims(pixel_array, axis=-1)
    affine = np.eye(4)
    
    nifti_img = nib.Nifti1Image(volume_3d, affine)
    nib.save(nifti_img, nifti_output_path)
    print(f"Converted DICOM -> NIfTI: {nifti_output_path}")

if __name__ == "__main__":
    create_synthetic_dicom("sample_tumor_scan.dcm", is_tumor=True)
    convert_dicom_to_nifti("sample_tumor_scan.dcm", "sample_brain_volume.nii.gz")
