# Copyright (c) 2026 Vipul Kumar (Solorush2021)
# Licensed under the Apache License, Version 2.0 (the "License");
# author: Vipul Kumar (Solorush2021)

"""
DICOM Header & Metadata Inspector Utility
========================================
Author: Vipul Kumar (Solorush2021)
Repository: Brain-Tumor-Detection

A production-ready Python command-line utility and module for loading, parsing,
inspecting, and validating DICOM (.dcm) files. Extract patient metadata, audit
SOP Instance UIDs for DICOM compliance & uniqueness, compute pixel array metrics,
and export audit reports in JSON format.

Features:
---------
- **DICOM Header Parsing**: Safely reads DICOM tags with support for anonymized fields.
- **Patient & Clinical Metadata Extraction**: Patient Name, ID, Sex, Birth Date, Modality,
  Study/Series descriptions, software versions, and hospital institution data.
- **SOP Instance & UID Verification**: Validates UID syntax (ISO/IEC 8824 format), checks
  SOP Class & Transfer Syntax descriptions, and detects duplicate SOP Instance UIDs.
- **Pixel Array Metrics**: Dimension shape, spatial pixel spacing, slice thickness,
  bit depth (Allocated/Stored/HighBit), Photometric Interpretation, min/max/mean/std/median/IQR,
  Hounsfield Unit (HU) rescaling, dynamic range, and Signal-to-Noise Ratio (SNR) estimates.
- **Batch Processing**: Recursively inspects directories containing DICOM datasets.
- **JSON Export & Visualization**: Export findings to JSON or render pixel intensity histograms.

Usage:
------
    # Inspect default sample DICOM file
    python dicom_header_inspector.py

    # Inspect specific DICOM file
    python dicom_header_inspector.py -i sample_tumor_scan.dcm

    # Inspect directory of DICOM files recursively and perform UID integrity check
    python dicom_header_inspector.py -i ./dicom_folder -r --check-uid

    # Export report to JSON and plot pixel intensity histogram
    python dicom_header_inspector.py -i sample_tumor_scan.dcm -j report.json -p --output-plot hist.png
"""

import os
import sys
import json
import re
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
import numpy as np
import pydicom
from pydicom.dataset import FileDataset
from pydicom.errors import InvalidDicomError

# Standard SOP Class UID Registry
KNOWN_SOP_CLASSES: Dict[str, str] = {
    "1.2.840.10008.5.1.4.1.1.4": "MR Image Storage",
    "1.2.840.10008.5.1.4.1.1.2": "CT Image Storage",
    "1.2.840.10008.5.1.4.1.1.7": "Secondary Capture Image Storage",
    "1.2.840.10008.5.1.4.1.1.1": "Computed Radiography Image Storage",
    "1.2.840.10008.5.1.4.1.1.128": "Positron Emission Tomography (PET) Image Storage",
    "1.2.840.10008.5.1.4.1.1.88.22": "Enhanced SR Storage",
    "1.2.840.10008.5.1.4.1.1.66.4": "Segmentation Storage",
    "1.2.840.10008.5.1.4.1.1.11.1": "Grayscale Softcopy Presentation State Storage",
}

# Standard Transfer Syntax UID Registry
KNOWN_TRANSFER_SYNTAXES: Dict[str, str] = {
    "1.2.840.10008.1.2": "Implicit VR Little Endian",
    "1.2.840.10008.1.2.1": "Explicit VR Little Endian",
    "1.2.840.10008.1.2.2": "Explicit VR Big Endian",
    "1.2.840.10008.1.2.4.50": "JPEG Baseline (Process 1)",
    "1.2.840.10008.1.2.4.70": "JPEG Lossless, Non-Hierarchical",
    "1.2.840.10008.1.2.4.90": "JPEG 2000 Image Compression (Lossless Only)",
    "1.2.840.10008.1.2.4.91": "JPEG 2000 Image Compression",
    "1.2.840.10008.1.2.5": "RLE Lossless",
}


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON Encoder supporting NumPy numeric types, PyDICOM types, Path objects, and sets."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer, np.signedinteger, np.unsignedinteger)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.complexfloating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (Path, set)):
            return str(obj)
        elif hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, dict)):
            return list(obj)
        try:
            return str(obj)
        except Exception:
            return super().default(obj)


def validate_uid_syntax(uid_str: str) -> Tuple[bool, str]:
    """
    Validates a DICOM Unique Identifier (UID) string against ISO/IEC 8824 & PS 3.5 standards.

    Args:
        uid_str (str): The UID string to validate.

    Returns:
        Tuple[bool, str]: (is_valid, validation_message)
    """
    if not uid_str or not isinstance(uid_str, str):
        return False, "UID is missing, empty, or not a string."
    
    uid_clean = str(uid_str).strip()
    if len(uid_clean) > 64:
        return False, f"UID length ({len(uid_clean)} chars) exceeds 64-character limit."
    
    if not re.match(r"^[0-9]+(\.[0-9]+)*$", uid_clean):
        return False, "UID contains invalid non-numeric characters or malformed dot structure."
    
    components = uid_clean.split(".")
    for comp in components:
        if len(comp) > 1 and comp.startswith("0"):
            return False, f"UID component '{comp}' contains illegal leading zero."
            
    return True, "Valid DICOM UID format."


def load_dicom_file(
    file_path: Union[str, Path],
    stop_before_pixels: bool = False,
    force: bool = False
) -> FileDataset:
    """
    Loads a DICOM file from the specified path using PyDICOM.

    Args:
        file_path (Union[str, Path]): Path to the DICOM file.
        stop_before_pixels (bool): If True, stops reading before pixel data (faster for header-only inspection).
        force (bool): Force reading even if missing DICOM preamble.

    Returns:
        FileDataset: PyDICOM dataset object.

    Raises:
        FileNotFoundError: If the file does not exist.
        InvalidDicomError: If the file is not a valid DICOM dataset.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"DICOM file not found at: {path}")
    
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=stop_before_pixels, force=force)
        return ds
    except Exception as err:
        raise InvalidDicomError(f"Failed to parse DICOM file '{path}': {err}") from err


def scan_directory(dir_path: Union[str, Path], recursive: bool = True) -> List[Path]:
    """
    Scans a directory for DICOM files. Checks file extensions (.dcm) as well as
    reading DICOM headers for files without extensions.

    Args:
        dir_path (Union[str, Path]): Path to search directory.
        recursive (bool): Search subdirectories recursively if True.

    Returns:
        List[Path]: List of valid DICOM file paths found.
    """
    root = Path(dir_path)
    if not root.is_dir():
        return []
    
    pattern = "**/*" if recursive else "*"
    dicom_files: List[Path] = []
    
    for item in root.glob(pattern):
        if item.is_file():
            if item.suffix.lower() == ".dcm":
                dicom_files.append(item)
            else:
                # Try reading preamble header
                try:
                    pydicom.dcmread(str(item), stop_before_pixels=True)
                    dicom_files.append(item)
                except Exception:
                    continue
                    
    return sorted(dicom_files)


def parse_patient_metadata(ds: FileDataset) -> Dict[str, Any]:
    """
    Parses patient and clinical metadata from a DICOM dataset.

    Args:
        ds (FileDataset): Loaded PyDICOM dataset object.

    Returns:
        Dict[str, Any]: Dictionary of extracted patient and clinical metadata fields.
    """
    def _get_val(tag_or_attr: str, default: str = "N/A") -> Any:
        try:
            val = getattr(ds, tag_or_attr, default)
            if val is None or val == "":
                return default
            return str(val)
        except Exception:
            return default

    # Extract standard DICOM Patient/Study fields
    metadata = {
        "patient_name": _get_val("PatientName"),
        "patient_id": _get_val("PatientID"),
        "patient_birth_date": _get_val("PatientBirthDate"),
        "patient_sex": _get_val("PatientSex"),
        "patient_age": _get_val("PatientAge"),
        "modality": _get_val("Modality"),
        "study_date": _get_val("StudyDate"),
        "study_time": _get_val("StudyTime"),
        "study_description": _get_val("StudyDescription"),
        "series_description": _get_val("SeriesDescription"),
        "institution_name": _get_val("InstitutionName"),
        "manufacturer": _get_val("Manufacturer"),
        "manufacturer_model_name": _get_val("ManufacturerModelName"),
        "software_versions": _get_val("SoftwareVersions"),
        "body_part_examined": _get_val("BodyPartExamined"),
        "protocol_name": _get_val("ProtocolName"),
    }
    return metadata


def check_sop_uids(
    inputs: Union[FileDataset, str, Path, List[Union[str, Path, FileDataset]]]
) -> Dict[str, Any]:
    """
    Inspects SOP Instance UIDs, SOP Class UIDs, Study/Series UIDs, and checks syntax and uniqueness.

    Args:
        inputs: A single PyDICOM dataset, file path, directory path, or list of file paths/datasets.

    Returns:
        Dict[str, Any]: Detailed UID audit report including validation status and duplicate detection.
    """
    datasets: List[Tuple[str, FileDataset]] = []

    if isinstance(inputs, FileDataset):
        datasets.append(("dataset_obj", inputs))
    elif isinstance(inputs, (str, Path)):
        p = Path(inputs)
        if p.is_dir():
            file_paths = scan_directory(p)
            for fp in file_paths:
                try:
                    ds = load_dicom_file(fp, stop_before_pixels=True)
                    datasets.append((str(fp), ds))
                except Exception:
                    continue
        elif p.is_file():
            try:
                ds = load_dicom_file(p, stop_before_pixels=True)
                datasets.append((str(p), ds))
            except Exception as e:
                return {"error": f"Failed to read DICOM file: {e}"}
    elif isinstance(inputs, list):
        for idx, elem in enumerate(inputs):
            if isinstance(elem, FileDataset):
                datasets.append((f"dataset_{idx}", elem))
            elif isinstance(elem, (str, Path)):
                try:
                    ds = load_dicom_file(elem, stop_before_pixels=True)
                    datasets.append((str(elem), ds))
                except Exception:
                    continue

    if not datasets:
        return {"error": "No valid DICOM datasets available for UID verification."}

    sop_instance_uids: Dict[str, List[str]] = {}
    sop_class_uids: Dict[str, List[str]] = {}
    study_instance_uids: Dict[str, List[str]] = {}
    series_instance_uids: Dict[str, List[str]] = {}
    syntax_errors: List[Dict[str, str]] = []
    file_uid_records: List[Dict[str, Any]] = []

    for source_label, ds in datasets:
        sop_instance = getattr(ds, "SOPInstanceUID", getattr(getattr(ds, "file_meta", {}), "MediaStorageSOPInstanceUID", None))
        sop_class = getattr(ds, "SOPClassUID", getattr(getattr(ds, "file_meta", {}), "MediaStorageSOPClassUID", None))
        study_instance = getattr(ds, "StudyInstanceUID", None)
        series_instance = getattr(ds, "SeriesInstanceUID", None)
        transfer_syntax = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)

        sop_inst_str = str(sop_instance) if sop_instance else "MISSING"
        sop_class_str = str(sop_class) if sop_class else "MISSING"
        study_inst_str = str(study_instance) if study_instance else "MISSING"
        series_inst_str = str(series_instance) if series_instance else "MISSING"
        trans_syntax_str = str(transfer_syntax) if transfer_syntax else "MISSING"

        # Validate SOP Instance UID syntax
        is_valid_sop, msg_sop = validate_uid_syntax(sop_inst_str)
        if not is_valid_sop:
            syntax_errors.append({"source": source_label, "uid_type": "SOPInstanceUID", "uid": sop_inst_str, "reason": msg_sop})

        # Track occurrences for duplicate detection
        if sop_inst_str != "MISSING":
            sop_instance_uids.setdefault(sop_inst_str, []).append(source_label)
        if sop_class_str != "MISSING":
            sop_class_uids.setdefault(sop_class_str, []).append(source_label)
        if study_inst_str != "MISSING":
            study_instance_uids.setdefault(study_inst_str, []).append(source_label)
        if series_inst_str != "MISSING":
            series_instance_uids.setdefault(series_inst_str, []).append(source_label)

        file_uid_records.append({
            "source": source_label,
            "sop_instance_uid": sop_inst_str,
            "sop_instance_uid_valid": is_valid_sop,
            "sop_class_uid": sop_class_str,
            "sop_class_name": KNOWN_SOP_CLASSES.get(sop_class_str, "Unknown SOP Class"),
            "study_instance_uid": study_inst_str,
            "series_instance_uid": series_inst_str,
            "transfer_syntax_uid": trans_syntax_str,
            "transfer_syntax_name": KNOWN_TRANSFER_SYNTAXES.get(trans_syntax_str, "Unknown Transfer Syntax"),
        })

    # Duplicate check
    duplicates = {uid: sources for uid, sources in sop_instance_uids.items() if len(sources) > 1}
    has_duplicates = len(duplicates) > 0

    return {
        "total_files_audited": len(datasets),
        "unique_sop_instance_uids_count": len(sop_instance_uids),
        "unique_study_uids_count": len(study_instance_uids),
        "unique_series_uids_count": len(series_instance_uids),
        "has_duplicate_sop_instance_uids": has_duplicates,
        "duplicate_sop_instance_uids": duplicates,
        "syntax_errors_count": len(syntax_errors),
        "syntax_errors": syntax_errors,
        "file_records": file_uid_records,
    }


def extract_pixel_metrics(ds: FileDataset) -> Dict[str, Any]:
    """
    Calculates 2D/3D pixel array statistics and acquisition metadata from a DICOM dataset.

    Args:
        ds (FileDataset): Loaded PyDICOM dataset object.

    Returns:
        Dict[str, Any]: Dictionary containing pixel dimensions, dtype, photometric interpretation,
                        statistical metrics (min, max, mean, std, median, IQR), HU scaling, and SNR.
    """
    metrics: Dict[str, Any] = {
        "has_pixel_data": False,
        "rows": getattr(ds, "Rows", None),
        "columns": getattr(ds, "Columns", None),
        "number_of_frames": getattr(ds, "NumberOfFrames", 1),
        "samples_per_pixel": getattr(ds, "SamplesPerPixel", 1),
        "photometric_interpretation": getattr(ds, "PhotometricInterpretation", "N/A"),
        "bits_allocated": getattr(ds, "BitsAllocated", None),
        "bits_stored": getattr(ds, "BitsStored", None),
        "high_bit": getattr(ds, "HighBit", None),
        "pixel_representation": "Signed (1)" if getattr(ds, "PixelRepresentation", 0) == 1 else "Unsigned (0)",
        "pixel_spacing": [float(x) for x in getattr(ds, "PixelSpacing", [])] if hasattr(ds, "PixelSpacing") else ["N/A", "N/A"],
        "slice_thickness": float(getattr(ds, "SliceThickness", 0.0)) if hasattr(ds, "SliceThickness") else "N/A",
        "rescale_slope": float(getattr(ds, "RescaleSlope", 1.0)),
        "rescale_intercept": float(getattr(ds, "RescaleIntercept", 0.0)),
        "window_center": str(getattr(ds, "WindowCenter", "N/A")),
        "window_width": str(getattr(ds, "WindowWidth", "N/A")),
    }

    try:
        arr = ds.pixel_array
        metrics["has_pixel_data"] = True
        metrics["array_shape"] = list(arr.shape)
        metrics["array_dtype"] = str(arr.dtype)

        # Statistical calculations
        arr_flat = arr.astype(np.float64).flatten()
        total_pixels = int(arr_flat.size)
        non_zero_mask = arr_flat != 0
        non_zero_pixels = int(np.count_nonzero(non_zero_mask))
        zero_percentage = round(float((total_pixels - non_zero_pixels) / total_pixels * 100.0), 2)

        min_val = float(np.min(arr_flat))
        max_val = float(np.max(arr_flat))
        mean_val = float(np.mean(arr_flat))
        std_val = float(np.std(arr_flat))
        median_val = float(np.median(arr_flat))
        p25 = float(np.percentile(arr_flat, 25))
        p75 = float(np.percentile(arr_flat, 75))
        iqr = float(p75 - p25)

        # Hounsfield Unit / Rescaled Intensity values
        rescale_slope = metrics["rescale_slope"]
        rescale_intercept = metrics["rescale_intercept"]
        scaled_min = min_val * rescale_slope + rescale_intercept
        scaled_max = max_val * rescale_slope + rescale_intercept

        # Signal-to-Noise Ratio (SNR) estimation on foreground (non-zero pixels)
        if non_zero_pixels > 0:
            fg_arr = arr_flat[non_zero_mask]
            fg_mean = float(np.mean(fg_arr))
            fg_std = float(np.std(fg_arr))
            snr_estimate = float(fg_mean / fg_std) if fg_std > 0 else 0.0
        else:
            snr_estimate = 0.0

        # Dynamic Range
        dynamic_range_raw = max_val - min_val
        dynamic_range_db = float(20.0 * np.log10(dynamic_range_raw)) if dynamic_range_raw > 0 else 0.0

        metrics["statistics"] = {
            "total_pixels": total_pixels,
            "non_zero_pixels": non_zero_pixels,
            "zero_percentage": zero_percentage,
            "min_intensity": min_val,
            "max_intensity": max_val,
            "mean_intensity": round(mean_val, 4),
            "std_intensity": round(std_val, 4),
            "median_intensity": median_val,
            "percentile_25": p25,
            "percentile_75": p75,
            "iqr": iqr,
            "rescaled_min_hu": round(scaled_min, 2),
            "rescaled_max_hu": round(scaled_max, 2),
            "dynamic_range_raw": dynamic_range_raw,
            "dynamic_range_db": round(dynamic_range_db, 2),
            "snr_foreground_estimate": round(snr_estimate, 4),
        }

    except Exception as err:
        metrics["has_pixel_data"] = False
        metrics["pixel_read_error"] = str(err)

    return metrics


def inspect_dicom(
    input_path: Union[str, Path],
    verbose: bool = False,
    check_uids: bool = True
) -> Dict[str, Any]:
    """
    Main inspection function that reads a DICOM file or directory and gathers metadata,
    UID integrity report, and pixel array statistics.

    Args:
        input_path (Union[str, Path]): Target file or directory path.
        verbose (bool): If True, include raw tag listings.
        check_uids (bool): Perform UID validation and uniqueness checks.

    Returns:
        Dict[str, Any]: Structured inspection report dictionary.
    """
    target = Path(input_path)
    if not target.exists():
        return {"error": f"Target path '{target}' does not exist."}

    is_dir = target.is_dir()
    report: Dict[str, Any] = {
        "inspector_version": "1.0.0",
        "author": "Vipul Kumar (Solorush2021)",
        "target_path": str(target.resolve()),
        "is_directory": is_dir,
    }

    if is_dir:
        files = scan_directory(target)
        report["dicom_file_count"] = len(files)
        if not files:
            report["error"] = f"No valid DICOM files found in directory '{target}'."
            return report
        
        if check_uids:
            report["uid_audit"] = check_sop_uids(files)
        
        # Detailed single-file metrics for first sample file in directory
        sample_file = files[0]
        try:
            ds = load_dicom_file(sample_file)
            report["sample_file"] = str(sample_file)
            report["patient_metadata"] = parse_patient_metadata(ds)
            report["pixel_metrics"] = extract_pixel_metrics(ds)
        except Exception as e:
            report["sample_file_error"] = str(e)
    else:
        try:
            ds = load_dicom_file(target)
            report["patient_metadata"] = parse_patient_metadata(ds)
            report["pixel_metrics"] = extract_pixel_metrics(ds)
            
            if check_uids:
                report["uid_audit"] = check_sop_uids(ds)
                
            if verbose:
                raw_elements = []
                for elem in ds:
                    if elem.VR != "OW" and elem.VR != "OB":
                        raw_elements.append({
                            "tag": str(elem.tag),
                            "name": elem.name,
                            "vr": elem.VR,
                            "value": str(elem.value)[:100]
                        })
                report["raw_tags"] = raw_elements

        except Exception as e:
            report["error"] = f"Failed to inspect DICOM file: {e}"

    return report


def format_inspection_report(report_data: Dict[str, Any], summary_only: bool = False) -> str:
    """
    Formats the inspection report dictionary into a clean CLI output string.

    Args:
        report_data (Dict[str, Any]): Inspection results dictionary.
        summary_only (bool): If True, outputs a concise high-level summary.

    Returns:
        str: Formatted text report.
    """
    if "error" in report_data:
        return f"\n[ERROR] {report_data['error']}\n"

    lines = []
    bar = "=" * 78
    subbar = "-" * 78

    lines.append(bar)
    lines.append(" [+] DICOM HEADER & METADATA INSPECTOR REPORT ")
    lines.append(" Author: Vipul Kumar (Solorush2021)")
    lines.append(bar)

    lines.append(f" Target Path       : {report_data.get('target_path')}")
    lines.append(f" Target Type       : {'Directory' if report_data.get('is_directory') else 'Single File'}")
    if report_data.get('is_directory'):
        lines.append(f" DICOM Files Found : {report_data.get('dicom_file_count', 0)}")
        if 'sample_file' in report_data:
            lines.append(f" Sample Inspected  : {report_data.get('sample_file')}")
    lines.append(subbar)

    # 1. Patient & Clinical Metadata
    meta = report_data.get("patient_metadata", {})
    if meta:
        lines.append(" [1] PATIENT & CLINICAL METADATA")
        lines.append(subbar)
        lines.append(f"   Patient Name         : {meta.get('patient_name')}")
        lines.append(f"   Patient ID           : {meta.get('patient_id')}")
        lines.append(f"   Patient Sex / Age    : {meta.get('patient_sex')} / {meta.get('patient_age')}")
        lines.append(f"   Birth Date           : {meta.get('patient_birth_date')}")
        lines.append(f"   Modality             : {meta.get('modality')}")
        lines.append(f"   Study Description    : {meta.get('study_description')}")
        lines.append(f"   Series Description   : {meta.get('series_description')}")
        lines.append(f"   Study Date / Time    : {meta.get('study_date')} {meta.get('study_time')}")
        lines.append(f"   Institution Name     : {meta.get('institution_name')}")
        lines.append(f"   Manufacturer / Model : {meta.get('manufacturer')} ({meta.get('manufacturer_model_name')})")
        lines.append(subbar)

    # 2. SOP Instance & UID Audit
    uid_audit = report_data.get("uid_audit", {})
    if uid_audit and not summary_only:
        lines.append(" [2] DICOM SOP INSTANCE & UID VERIFICATION")
        lines.append(subbar)
        lines.append(f"   Audited Files Count  : {uid_audit.get('total_files_audited')}")
        lines.append(f"   Unique SOP Inst UIDs : {uid_audit.get('unique_sop_instance_uids_count')}")
        lines.append(f"   Unique Study UIDs    : {uid_audit.get('unique_study_uids_count')}")
        lines.append(f"   Unique Series UIDs   : {uid_audit.get('unique_series_uids_count')}")
        
        has_dups = uid_audit.get("has_duplicate_sop_instance_uids", False)
        dup_status = "[WARN] DUPLICATES DETECTED" if has_dups else "[PASS] Unique SOP Instance UIDs"
        lines.append(f"   UID Uniqueness Check : {dup_status}")
        
        syn_errors = uid_audit.get("syntax_errors_count", 0)
        syn_status = f"[WARN] {syn_errors} SYNTAX ERROR(S)" if syn_errors > 0 else "[PASS] Valid ISO/IEC 8824 Syntax"
        lines.append(f"   UID Syntax Audit     : {syn_status}")

        records = uid_audit.get("file_records", [])
        if records and len(records) <= 3:
            for rec in records:
                lines.append(f"   -> SOP Class UID     : {rec.get('sop_class_uid')} ({rec.get('sop_class_name')})")
                lines.append(f"   -> SOP Instance UID  : {rec.get('sop_instance_uid')}")
                lines.append(f"   -> Transfer Syntax   : {rec.get('transfer_syntax_uid')} ({rec.get('transfer_syntax_name')})")
        lines.append(subbar)

    # 3. Pixel Array Metrics
    pix = report_data.get("pixel_metrics", {})
    if pix and pix.get("has_pixel_data"):
        lines.append(" [3] PIXEL ARRAY & ACQUISITION METRICS")
        lines.append(subbar)
        lines.append(f"   Dimensions (R x C)   : {pix.get('rows')} x {pix.get('columns')} (Frames: {pix.get('number_of_frames')})")
        lines.append(f"   Array Shape & Type   : {pix.get('array_shape')} [{pix.get('array_dtype')}]")
        lines.append(f"   Photometric Interp   : {pix.get('photometric_interpretation')}")
        lines.append(f"   Bit Allocation       : {pix.get('bits_allocated')} bits allocated, {pix.get('bits_stored')} stored (High Bit: {pix.get('high_bit')})")
        lines.append(f"   Pixel Representation : {pix.get('pixel_representation')}")
        lines.append(f"   Pixel Spacing (mm)   : {pix.get('pixel_spacing')}")
        lines.append(f"   Slice Thickness (mm) : {pix.get('slice_thickness')}")
        lines.append(f"   Rescale Slope/Inter  : {pix.get('rescale_slope')} / {pix.get('rescale_intercept')}")

        stats = pix.get("statistics", {})
        if stats:
            lines.append("   --- Pixel Intensity Statistics ---")
            lines.append(f"   Min / Max Intensity  : {stats.get('min_intensity')} / {stats.get('max_intensity')}")
            lines.append(f"   Mean +- Std Dev      : {stats.get('mean_intensity')} +- {stats.get('std_intensity')}")
            lines.append(f"   Median (IQR)         : {stats.get('median_intensity')} (IQR: {stats.get('iqr')})")
            lines.append(f"   Rescaled HU Range    : [{stats.get('rescaled_min_hu')} HU, {stats.get('rescaled_max_hu')} HU]")
            lines.append(f"   Non-Zero Pixels      : {stats.get('non_zero_pixels')} / {stats.get('total_pixels')} (Background: {stats.get('zero_percentage')}%)")
            lines.append(f"   Foreground SNR Est.  : {stats.get('snr_foreground_estimate')} (Ratio)")
            lines.append(f"   Dynamic Range        : {stats.get('dynamic_range_raw')} raw span ({stats.get('dynamic_range_db')} dB)")
        lines.append(subbar)

    # 4. Raw Tags preview if verbose
    raw_tags = report_data.get("raw_tags", [])
    if raw_tags and not summary_only:
        lines.append(f" [4] EXTENDED DICOM TAGS ({len(raw_tags)} elements)")
        lines.append(subbar)
        for tag in raw_tags[:20]:
            lines.append(f"   {tag['tag']} {tag['name']:<30} [{tag['vr']}] : {tag['value']}")
        if len(raw_tags) > 20:
            lines.append(f"   ... and {len(raw_tags) - 20} more tags.")
        lines.append(subbar)

    lines.append(bar)
    return "\n".join(lines)


def plot_pixel_histogram(
    ds: FileDataset,
    output_path: Optional[Union[str, Path]] = None,
    show: bool = False
) -> None:
    """
    Plots pixel intensity histogram for a DICOM image.

    Args:
        ds (FileDataset): PyDICOM dataset with pixel_array.
        output_path (Optional[Union[str, Path]]): Destination file path to save plot.
        show (bool): If True, calls plt.show() to render interactively.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib is required for histogram plotting. Please run 'pip install matplotlib'.")
        return

    if not hasattr(ds, "pixel_array"):
        print("[WARN] Dataset does not contain pixel data.")
        return

    arr = ds.pixel_array.astype(np.float64).flatten()
    patient_id = getattr(ds, "PatientID", "Unknown Patient")
    modality = getattr(ds, "Modality", "Scan")

    plt.figure(figsize=(9, 5))
    plt.hist(arr, bins=60, color="#1f77b4", edgecolor="black", alpha=0.75)
    plt.title(f"Pixel Intensity Distribution ({modality} - ID: {patient_id})", fontsize=12, fontweight="bold")
    plt.xlabel("Pixel Intensity / HU", fontsize=10)
    plt.ylabel("Pixel Count", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(out_p), dpi=300)
        print(f"[+] Histogram saved to: {out_p.resolve()}")

    if show:
        plt.show()
    
    plt.close()


def export_json(report_data: Dict[str, Any], output_path: Union[str, Path]) -> None:
    """
    Exports the inspection report data to a formatted JSON file.

    Args:
        report_data (Dict[str, Any]): Inspection results dictionary.
        output_path (Union[str, Path]): JSON file path.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, cls=NumpyJSONEncoder)
    print(f"[+] Report exported to JSON: {out_p.resolve()}")


def main() -> None:
    """
    Command Line Interface entry point for DICOM Header Inspector.
    """
    # Configure stdout UTF-8 encoding on Windows if supported
    if getattr(sys.stdout, "reconfigure", None):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    default_sample = Path("sample_tumor_scan.dcm")

    parser = argparse.ArgumentParser(
        description="[+] DICOM Header & Metadata Inspector Utility - Created by Vipul Kumar (Solorush2021)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
---------
  python dicom_header_inspector.py -i sample_tumor_scan.dcm
  python dicom_header_inspector.py -i ./dicom_folder -r --check-uid
  python dicom_header_inspector.py -i sample_tumor_scan.dcm -j audit_report.json -p --output-plot hist.png
        """
    )

    parser.add_argument(
        "-i", "--input",
        type=str,
        default=str(default_sample) if default_sample.exists() else None,
        help="Path to input DICOM file (.dcm) or directory containing DICOM files."
    )
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Recursively scan subdirectories for DICOM files when --input is a directory."
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Display extended DICOM tags and VR data."
    )
    parser.add_argument(
        "-s", "--summary-only",
        action="store_true",
        help="Display concise high-level summary instead of full report."
    )
    parser.add_argument(
        "--check-uid",
        action="store_true",
        default=True,
        help="Perform SOP Instance UID syntax & uniqueness verification (enabled by default)."
    )
    parser.add_argument(
        "-j", "--export-json",
        type=str,
        help="Path to export inspection report in JSON format."
    )
    parser.add_argument(
        "-p", "--plot-histogram",
        action="store_true",
        help="Generate and display/save pixel intensity histogram."
    )
    parser.add_argument(
        "--output-plot",
        type=str,
        default="dicom_pixel_histogram.png",
        help="Output image path for saved pixel intensity histogram (default: dicom_pixel_histogram.png)."
    )

    args = parser.parse_args()

    if not args.input:
        parser.print_help()
        print("\n[ERROR] Please specify an input DICOM file or directory using -i / --input.")
        sys.exit(1)

    target_path = Path(args.input)
    if not target_path.exists():
        print(f"\n[ERROR] Input path '{args.input}' does not exist.")
        sys.exit(1)

    # Perform inspection
    report_data = inspect_dicom(
        input_path=target_path,
        verbose=args.verbose,
        check_uids=args.check_uid
    )

    # Output text report to CLI
    formatted_report = format_inspection_report(report_data, summary_only=args.summary_only)
    print(formatted_report)

    # Export to JSON if requested
    if args.export_json:
        export_json(report_data, args.export_json)

    # Plot histogram if requested
    if args.plot_histogram:
        if target_path.is_file():
            try:
                ds = load_dicom_file(target_path)
                plot_pixel_histogram(ds, output_path=args.output_plot, show=False)
            except Exception as e:
                print(f"[WARN] Failed to plot histogram: {e}")
        elif target_path.is_dir():
            files = scan_directory(target_path, recursive=args.recursive)
            if files:
                try:
                    ds = load_dicom_file(files[0])
                    plot_pixel_histogram(ds, output_path=args.output_plot, show=False)
                except Exception as e:
                    print(f"[WARN] Failed to plot histogram for sample file: {e}")


if __name__ == "__main__":
    main()

