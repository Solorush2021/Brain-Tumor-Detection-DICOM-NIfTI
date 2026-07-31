# Copyright (c) 2026 Vipul Kumar (Solorush2021)
# Licensed under the Apache License, Version 2.0 (the "License");
# author: Vipul Kumar (Solorush2021)
"""
================================================================================
3D NIfTI & Medical Imaging Visualizer (Skull-Stripping & Tumor Bounding Box)
================================================================================
Author/Developer: Vipul Kumar (Solorush2021)
License: Apache License 2.0

Description:
    An interactive enterprise-grade medical imaging suite for 3D NIfTI (.nii, .nii.gz)
    and 2D medical images (DICOM / PNG / JPG). Performs brain skull-stripping simulation
    using 3D mathematical morphology, extracts tumor regions, computes 3D bounding boxes
    and volumetric statistics, and provides both high-density terminal ASCII visualizer
    and interactive Matplotlib 3D slice visualization with animation export.
================================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import scipy.ndimage as ndi
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from matplotlib.patches import Rectangle
import nibabel as nib
from PIL import Image

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False


# ==============================================================================
# SECTION 1: SYNTHETIC DATA GENERATOR & DATA LOADERS
# ==============================================================================

def generate_synthetic_brain_volume(
    shape=(128, 128, 64),
    voxel_spacing=(1.0, 1.0, 1.5),
    add_tumor=True,
    tumor_radius=12.0,
    tumor_center=(75, 60, 32),
    output_path=None
):
    """
    Generates a realistic synthetic 3D MRI T2-FLAIR brain volume with skull, CSF,
    gray/white matter, and optional hyperintense brain tumor core with surrounding edema.

    Parameters:
        shape (tuple): (dim_x, dim_y, dim_z) volume shape. Default (128, 128, 64).
        voxel_spacing (tuple): Voxel dimensions in mm (dx, dy, dz).
        add_tumor (bool): Whether to embed a tumor artifact.
        tumor_radius (float): Radius of the tumor core in voxels.
        tumor_center (tuple): Center coordinate (cx, cy, cz) of tumor.
        output_path (str): Optional path to save .nii.gz file.

    Returns:
        tuple: (volume_3d, affine_matrix)
    """
    nx, ny, nz = shape
    volume = np.zeros(shape, dtype=np.float32)

    # Coordinate grids centered in brain
    x = np.arange(nx)
    y = np.arange(ny)
    z = np.arange(nz)
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')

    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    # 1. Scalp / Outer Head Ellipsoid
    head_mask = (((xx - cx) / (nx * 0.42))**2 + 
                 ((yy - cy) / (ny * 0.45))**2 + 
                 ((zz - cz) / (nz * 0.42))**2) <= 1.0
    volume[head_mask] = 120.0  # Soft tissue scalp intensity

    # 2. Skull Bone Ring (low intensity bone)
    skull_outer = head_mask
    skull_inner = (((xx - cx) / (nx * 0.38))**2 + 
                   ((yy - cy) / (ny * 0.41))**2 + 
                   ((zz - cz) / (nz * 0.38))**2) <= 1.0
    skull_mask = skull_outer & (~skull_inner)
    volume[skull_mask] = 35.0  # Dark bone intensity in T2

    # 3. CSF Space (Cerebrospinal Fluid surrounding brain)
    csf_inner = (((xx - cx) / (nx * 0.36))**2 + 
                 ((yy - cy) / (ny * 0.39))**2 + 
                 ((zz - cz) / (nz * 0.36))**2) <= 1.0
    csf_mask = skull_inner & (~csf_inner)
    volume[csf_mask] = 200.0

    # 4. Brain Parenchyma (Gray / White Matter blend)
    brain_mask = csf_inner
    dist_from_center = np.sqrt(((xx - cx) / (nx * 0.36))**2 + 
                               ((yy - cy) / (ny * 0.39))**2 + 
                               ((zz - cz) / (nz * 0.36))**2)
    # Add gyri/sulci anatomical variations using sinusoidal noise
    noise_pattern = 0.15 * np.sin(xx / 4.0) * np.cos(yy / 4.0) * np.sin(zz / 4.0)
    base_brain = 550.0 + 150.0 * (1.0 - dist_from_center) + noise_pattern * 200.0
    volume[brain_mask] = base_brain[brain_mask]

    # Ventricles (dark inner cavities)
    v_left = (((xx - (cx - 10)) / 6.0)**2 + ((yy - cy) / 18.0)**2 + ((zz - cz) / 10.0)**2) <= 1.0
    v_right = (((xx - (cx + 10)) / 6.0)**2 + ((yy - cy) / 18.0)**2 + ((zz - cz) / 10.0)**2) <= 1.0
    volume[v_left | v_right] = 180.0

    # 5. Tumor Embedding (Hyperintense T2-FLAIR signal with Edema)
    if add_tumor:
        tc_x, tc_y, tc_z = tumor_center
        dist_tumor = np.sqrt((xx - tc_x)**2 + (yy - tc_y)**2 + (zz - tc_z)**2)
        
        # Edema region (halo)
        edema_mask = (dist_tumor <= (tumor_radius * 1.8)) & brain_mask
        volume[edema_mask] = np.maximum(volume[edema_mask], 750.0 + 200.0 * (1.0 - dist_tumor[edema_mask] / (tumor_radius * 1.8)))

        # Tumor core (intense focal signal)
        core_mask = (dist_tumor <= tumor_radius) & brain_mask
        volume[core_mask] = 1350.0 + 350.0 * (1.0 - dist_tumor[core_mask] / tumor_radius)

    # Add Gaussian Rician-like MRI noise
    noise = np.random.normal(0, 15.0, shape)
    volume = np.clip(volume + noise, 0, None)

    # Construct Affine Matrix with voxel resolution
    affine = np.diag([voxel_spacing[0], voxel_spacing[1], voxel_spacing[2], 1.0])

    if output_path:
        nifti_img = nib.Nifti1Image(volume.astype(np.float32), affine)
        nib.save(nifti_img, output_path)
        print(f"[NIfTI Visualizer] Generated synthetic NIfTI volume: {output_path} (Shape: {shape})")

    return volume, affine


def load_medical_volume(file_path):
    """
    Loads 3D NIfTI (.nii, .nii.gz), DICOM (.dcm), or 2D image formats (.png, .jpg).

    Returns:
        tuple: (volume_3d, voxel_spacing, metadata_dict)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")

    ext = file_path.lower()
    
    if ext.endswith('.nii') or ext.endswith('.nii.gz'):
        nifti_img = nib.load(file_path)
        volume = np.asanyarray(nifti_img.dataobj, dtype=np.float32)
        header = nifti_img.header
        zooms = header.get_zooms()[:3] if header is not None else (1.0, 1.0, 1.0)
        metadata = {'format': 'NIfTI', 'zooms': zooms, 'affine': nifti_img.affine}
        return volume, zooms, metadata

    elif ext.endswith('.dcm'):
        if not HAS_PYDICOM:
            raise ImportError("pydicom package required to load DICOM files.")
        dcm = pydicom.dcmread(file_path)
        pixel_array = dcm.pixel_array.astype(np.float32)
        if pixel_array.ndim == 2:
            volume = np.expand_dims(pixel_array, axis=-1)
        else:
            volume = pixel_array
        ps = getattr(dcm, 'PixelSpacing', [1.0, 1.0])
        st = getattr(dcm, 'SliceThickness', 1.0)
        zooms = (float(ps[0]), float(ps[1]), float(st))
        metadata = {'format': 'DICOM', 'zooms': zooms, 'patient_name': str(getattr(dcm, 'PatientName', 'Unknown'))}
        return volume, zooms, metadata

    elif ext.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
        img = Image.open(file_path).convert('L')
        arr = np.array(img, dtype=np.float32)
        volume = np.expand_dims(arr, axis=-1)
        zooms = (1.0, 1.0, 1.0)
        metadata = {'format': 'Image2D', 'zooms': zooms}
        return volume, zooms, metadata

    else:
        raise ValueError(f"Unsupported file format: {file_path}")


# ==============================================================================
# SECTION 2: SKULL-STRIPPING SIMULATION & MORPHOLOGY
# ==============================================================================

def simulate_skull_stripping(volume, threshold_ratio=0.18, closing_radius=3, gaussian_sigma=1.0):
    """
    Simulates 3D Brain Skull-Stripping (Brain Extraction Tool / BET simulation).
    Uses 3D thresholding, Otsu-inspired background separation, Gaussian smoothing,
    and 3D morphological binary opening/closing to isolate the brain parenchyma.

    Parameters:
        volume (ndarray): 3D brain intensity array.
        threshold_ratio (float): Fraction of max volume intensity for brain threshold.
        closing_radius (int): Structuring element radius for morphological operations.
        gaussian_sigma (float): Smoothing factor before thresholding.

    Returns:
        tuple: (stripped_volume, binary_brain_mask)
    """
    # 1. Smooth intensity to reduce high-frequency MRI noise
    smoothed = ndi.gaussian_filter(volume, sigma=gaussian_sigma)

    # 2. Otsu-like thresholding relative to peak intensity
    val_max = np.max(smoothed)
    val_min = np.min(smoothed)
    threshold = val_min + threshold_ratio * (val_max - val_min)
    binary_initial = smoothed > threshold

    # Handle 2D volume case (depth = 1) vs 3D volume
    is_2d = (volume.shape[2] == 1)

    if is_2d:
        struct_elem = ndi.generate_binary_structure(2, 1)
        # 3. Morphological opening to detach scalp bridges
        opened = ndi.binary_opening(binary_initial[:, :, 0], structure=struct_elem, iterations=closing_radius)
        # 4. Fill internal holes (ventricles, white matter gaps)
        filled = ndi.binary_fill_holes(opened)
        # 5. Connected component extraction - keep largest component (brain core)
        labeled, num_features = ndi.label(filled)
        if num_features > 0:
            sizes = ndi.sum(filled, labeled, range(1, num_features + 1))
            largest_label = np.argmax(sizes) + 1
            brain_mask_2d = (labeled == largest_label)
        else:
            brain_mask_2d = filled
        
        # Expand back to (H, W, 1)
        brain_mask = np.expand_dims(brain_mask_2d, axis=-1)
    else:
        struct_elem = ndi.generate_binary_structure(3, 1)
        # 3D Binary Opening & Fill Holes
        opened = ndi.binary_opening(binary_initial, structure=struct_elem, iterations=closing_radius)
        
        # Per-slice fill holes for robust brain boundary recovery
        filled = np.zeros_like(opened, dtype=bool)
        for z in range(opened.shape[2]):
            filled[:, :, z] = ndi.binary_fill_holes(opened[:, :, z])

        # Connected component extraction
        labeled, num_features = ndi.label(filled)
        if num_features > 0:
            sizes = ndi.sum(filled, labeled, range(1, num_features + 1))
            largest_label = np.argmax(sizes) + 1
            brain_mask = (labeled == largest_label)
        else:
            brain_mask = filled

    # Smooth the final mask boundary
    brain_mask_smoothed = ndi.binary_dilation(brain_mask, iterations=1)
    stripped_volume = np.where(brain_mask_smoothed, volume, 0.0)

    return stripped_volume, brain_mask_smoothed


# ==============================================================================
# SECTION 3: TUMOR DETECTION & BOUNDING BOX OVERLAYS
# ==============================================================================

def detect_tumor_bounding_boxes(
    volume,
    brain_mask=None,
    voxel_spacing=(1.0, 1.0, 1.0),
    intensity_percentile=92.0,
    min_tumor_voxels=15
):
    """
    Detects hyperintense brain tumor candidate regions, computes 3D bounding box
    coordinates, voxel counts, volumetric size in mm^3 / cm^3, and slice-by-slice 2D bounding boxes.

    Returns:
        dict: Tumor detection report containing 3D bbox, centroid, volume stats, and per-slice 2D bboxes.
    """
    if brain_mask is not None:
        brain_intensities = volume[brain_mask]
    else:
        brain_intensities = volume[volume > np.mean(volume)]

    if len(brain_intensities) == 0:
        return {'detected': False, 'msg': 'No brain tissue present.'}

    # Threshold for high-intensity tumor signal within brain parenchyma
    cutoff = np.percentile(brain_intensities, intensity_percentile)
    
    if brain_mask is not None:
        tumor_candidates = (volume >= cutoff) & brain_mask
    else:
        tumor_candidates = (volume >= cutoff)

    labeled, num_features = ndi.label(tumor_candidates)
    if num_features == 0:
        return {'detected': False, 'msg': 'No tumor candidates exceeding intensity threshold.'}

    # Find largest hyperintense component
    component_sizes = ndi.sum(tumor_candidates, labeled, range(1, num_features + 1))
    valid_components = np.where(component_sizes >= min_tumor_voxels)[0] + 1

    if len(valid_components) == 0:
        return {'detected': False, 'msg': f'No tumor component with > {min_tumor_voxels} voxels.'}

    # Select largest component
    largest_comp_idx = valid_components[np.argmax(component_sizes[valid_components - 1])]
    tumor_mask = (labeled == largest_comp_idx)

    # 3D Bounding Box: (x_min, x_max, y_min, y_max, z_min, z_max)
    coords = np.argwhere(tumor_mask)
    x_min, y_min, z_min = coords.min(axis=0)
    x_max, y_max, z_max = coords.max(axis=0)

    # Centroid calculation
    centroid = coords.mean(axis=0)

    # Volumetric statistics
    voxel_vol_mm3 = voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2]
    total_voxels = len(coords)
    volume_mm3 = total_voxels * voxel_vol_mm3
    volume_cm3 = volume_mm3 / 1000.0

    # Extract 2D Bounding Boxes for Axial (Z), Coronal (Y), Sagittal (X) planes
    slice_bboxes_axial = {}
    for z in range(z_min, z_max + 1):
        slice_coords = np.argwhere(tumor_mask[:, :, z])
        if len(slice_coords) > 0:
            sx_min, sy_min = slice_coords.min(axis=0)
            sx_max, sy_max = slice_coords.max(axis=0)
            slice_bboxes_axial[z] = (sx_min, sy_min, sx_max - sx_min + 1, sy_max - sy_min + 1)

    slice_bboxes_coronal = {}
    for y in range(y_min, y_max + 1):
        slice_coords = np.argwhere(tumor_mask[:, y, :])
        if len(slice_coords) > 0:
            sx_min, sz_min = slice_coords.min(axis=0)
            sx_max, sz_max = slice_coords.max(axis=0)
            slice_bboxes_coronal[y] = (sx_min, sz_min, sx_max - sx_min + 1, sz_max - sz_min + 1)

    slice_bboxes_sagittal = {}
    for x in range(x_min, x_max + 1):
        slice_coords = np.argwhere(tumor_mask[x, :, :])
        if len(slice_coords) > 0:
            sy_min, sz_min = slice_coords.min(axis=0)
            sy_max, sz_max = slice_coords.max(axis=0)
            slice_bboxes_sagittal[x] = (sy_min, sz_min, sy_max - sy_min + 1, sz_max - sz_min + 1)

    return {
        'detected': True,
        'bbox_3d': (int(x_min), int(x_max), int(y_min), int(y_max), int(z_min), int(z_max)),
        'centroid': (float(centroid[0]), float(centroid[1]), float(centroid[2])),
        'voxel_count': int(total_voxels),
        'volume_mm3': float(volume_mm3),
        'volume_cm3': float(volume_cm3),
        'peak_intensity': float(np.max(volume[tumor_mask])),
        'tumor_mask': tumor_mask,
        'slice_bboxes': {
            'axial': slice_bboxes_axial,
            'coronal': slice_bboxes_coronal,
            'sagittal': slice_bboxes_sagittal
        }
    }


# ==============================================================================
# SECTION 4: HIGH-DENSITY TERMINAL ASCII VISUALIZER
# ==============================================================================

ASCII_RAMP_STANDARD = " .:-=+*#%@"
ASCII_RAMP_DENSE    = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

def render_ascii_slice(
    slice_2d,
    bbox_2d=None,
    width=70,
    height=35,
    char_set=ASCII_RAMP_STANDARD,
    color_ansi=True
):
    """
    Renders a 2D array slice as a formatted ASCII matrix with bounding box overlay.

    Parameters:
        slice_2d (ndarray): 2D spatial slice array.
        bbox_2d (tuple): (x_min, y_min, w, h) bounding box on the slice.
        width (int): Target ASCII output width characters.
        height (int): Target ASCII output height lines.
        char_set (str): Gradient string of ASCII characters.
        color_ansi (bool): Enables colored ANSI terminal formatting.

    Returns:
        str: ASCII rendered string.
    """
    h_orig, w_orig = slice_2d.shape

    # Resize slice array to target ASCII grid dimensions
    zoom_y = height / float(h_orig)
    zoom_x = width / float(w_orig)
    resized_slice = ndi.zoom(slice_2d, (zoom_y, zoom_x), order=1)

    min_val, max_val = np.min(resized_slice), np.max(resized_slice)
    range_val = max_val - min_val if (max_val - min_val) > 0 else 1.0
    norm_slice = (resized_slice - min_val) / range_val

    num_chars = len(char_set) - 1

    # Prepare bounding box boundaries scaled to ASCII grid
    bbox_ascii = None
    if bbox_2d is not None:
        bx, by, bw, bh = bbox_2d
        ax_min = int(round(bx * zoom_x))
        ax_max = int(round((bx + bw) * zoom_x))
        ay_min = int(round(by * zoom_y))
        ay_max = int(round((by + bh) * zoom_y))
        bbox_ascii = (ax_min, ax_max, ay_min, ay_max)

    # ANSI Escape Codes for CLI styling
    RED_BOLD = "\033[1;31m" if color_ansi else ""
    CYAN = "\033[0;36m" if color_ansi else ""
    RESET = "\033[0m" if color_ansi else ""

    lines = []
    # Border Top
    lines.append(CYAN + "+" + "-" * width + "+" + RESET)

    for r in range(height):
        row_chars = [CYAN + "|" + RESET]
        for c in range(width):
            val = norm_slice[r, c]
            char_idx = int(round(val * num_chars))
            char = char_set[min(max(char_idx, 0), num_chars)]

            # Check if point falls on tumor bounding box boundary
            is_bbox_border = False
            if bbox_ascii is not None:
                ax_min, ax_max, ay_min, ay_max = bbox_ascii
                if (ay_min <= r <= ay_max and (c == ax_min or c == ax_max)) or \
                   (ax_min <= c <= ax_max and (r == ay_min or r == ay_max)):
                    is_bbox_border = True

            if is_bbox_border:
                row_chars.append(RED_BOLD + "#" + RESET)
            else:
                row_chars.append(char)

        row_chars.append(CYAN + "|" + RESET)
        lines.append("".join(row_chars))

    # Border Bottom
    lines.append(CYAN + "+" + "-" * width + "+" + RESET)
    return "\n".join(lines)


def play_ascii_terminal_animation(
    volume,
    detection_report=None,
    plane='axial',
    frame_delay=0.08,
    ascii_width=70,
    ascii_height=35
):
    """
    Plays an animated slice-by-slice ASCII movie directly in the terminal CLI window.
    """
    dim_x, dim_y, dim_z = volume.shape

    if plane == 'axial':
        total_slices = dim_z
    elif plane == 'coronal':
        total_slices = dim_y
    else:
        total_slices = dim_x

    print("\033[2J")  # Clear terminal screen
    print(f"=== ANIMATING ASCII MRI BRAIN VOLUME ({plane.upper()} PLANE) ===")
    print("Press Ctrl+C to stop animation...\n")

    slice_bboxes = detection_report.get('slice_bboxes', {}).get(plane, {}) if detection_report and detection_report.get('detected') else {}

    try:
        for idx in range(total_slices):
            if plane == 'axial':
                slice_data = volume[:, :, idx]
            elif plane == 'coronal':
                slice_data = volume[:, idx, :]
            else:
                slice_data = volume[idx, :, :]

            bbox_2d = slice_bboxes.get(idx, None)

            ascii_str = render_ascii_slice(
                slice_data,
                bbox_2d=bbox_2d,
                width=ascii_width,
                height=ascii_height,
                color_ansi=True
            )

            status_str = f"Slice {idx + 1}/{total_slices} | Plane: {plane.upper()}"
            if bbox_2d:
                status_str += f" | \033[1;31m[TUMOR DETECTED (BBox: {bbox_2d})]\033[0m"
            else:
                status_str += " | Normal Tissue"

            # Move cursor home and print slice
            sys.stdout.write("\033[H")
            sys.stdout.write(f"{status_str}\n{ascii_str}\n")
            sys.stdout.flush()
            time.sleep(frame_delay)
    except KeyboardInterrupt:
        print("\n[ASCII Visualizer] Animation interrupted by user.")


# ==============================================================================
# SECTION 5: MATPLOTLIB INTERACTIVE 3D SLICE VISUALIZER & GUI
# ==============================================================================

class InteractiveNiftiVisualizer:
    """
    Interactive Matplotlib Graphical GUI Visualizer with plane selection,
    slice slider, skull-stripping toggle, bounding box overlay, and crosshair cursor.
    """
    def __init__(self, raw_volume, stripped_volume=None, detection_report=None, voxel_spacing=(1.0, 1.0, 1.0)):
        self.raw_volume = raw_volume
        self.stripped_volume = stripped_volume if stripped_volume is not None else raw_volume
        self.detection_report = detection_report if detection_report else {'detected': False}
        self.voxel_spacing = voxel_spacing

        self.current_volume = self.raw_volume
        self.current_plane = 'axial'
        self.show_bbox = True
        self.use_stripped = False

        self.dim_x, self.dim_y, self.dim_z = self.raw_volume.shape
        self.current_slice_idx = self.dim_z // 2

        # Setup GUI Figure
        self.fig = plt.figure(figsize=(13, 8))
        self.fig.canvas.manager.set_window_title("3D NIfTI Brain Visualizer - Vipul Kumar")

        # Layout axes: Main Slice (Left), Orthogonal Slice (Right Top), Info Panel (Right Bottom)
        self.ax_main = self.fig.add_axes([0.05, 0.20, 0.50, 0.72])
        self.ax_ortho = self.fig.add_axes([0.58, 0.52, 0.38, 0.40])
        self.ax_info = self.fig.add_axes([0.58, 0.18, 0.38, 0.30])
        self.ax_info.axis('off')

        # Interactive Controls Axes
        self.ax_slider = self.fig.add_axes([0.12, 0.08, 0.40, 0.04])
        self.ax_radio_plane = self.fig.add_axes([0.05, 0.02, 0.15, 0.12])
        self.ax_btn_strip = self.fig.add_axes([0.22, 0.02, 0.15, 0.05])
        self.ax_btn_bbox = self.fig.add_axes([0.39, 0.02, 0.15, 0.05])

        # Slider Widget
        self.slider = Slider(
            self.ax_slider, 'Slice Index', 0, self.dim_z - 1,
            valinit=self.current_slice_idx, valstep=1, valfmt='%d'
        )
        self.slider.on_changed(self.on_slice_change)

        # Plane Select Widget
        self.radio_plane = RadioButtons(self.ax_radio_plane, ('Axial', 'Coronal', 'Sagittal'), active=0)
        self.radio_plane.on_clicked(self.on_plane_change)

        # Button Widgets
        self.btn_strip = Button(self.ax_btn_strip, 'Toggle Skull Strip', color='lightgray', hovercolor='lightblue')
        self.btn_strip.on_clicked(self.toggle_skull_strip)

        self.btn_bbox = Button(self.ax_btn_bbox, 'Toggle Bounding Box', color='lightgray', hovercolor='lightgreen')
        self.btn_bbox.on_clicked(self.toggle_bbox)

        self.update_display()

    def get_slice_data(self, volume, plane, idx):
        if plane == 'axial':
            return volume[:, :, idx].T
        elif plane == 'coronal':
            return volume[:, idx, :].T
        else:
            return volume[idx, :, :].T

    def get_orthogonal_slice(self, volume, plane, idx):
        if plane == 'axial':
            return volume[:, self.dim_y // 2, :].T  # Coronal slice
        elif plane == 'coronal':
            return volume[:, :, self.dim_z // 2].T  # Axial slice
        else:
            return volume[:, :, self.dim_z // 2].T  # Axial slice

    def on_slice_change(self, val):
        self.current_slice_idx = int(val)
        self.update_display()

    def on_plane_change(self, label):
        self.current_plane = label.lower()
        if self.current_plane == 'axial':
            max_val = self.dim_z - 1
        elif self.current_plane == 'coronal':
            max_val = self.dim_y - 1
        else:
            max_val = self.dim_x - 1

        self.slider.valmax = max_val
        self.slider.ax.set_xlim(0, max_val)
        self.current_slice_idx = max_val // 2
        self.slider.set_val(self.current_slice_idx)
        self.update_display()

    def toggle_skull_strip(self, event):
        self.use_stripped = not self.use_stripped
        self.current_volume = self.stripped_volume if self.use_stripped else self.raw_volume
        self.btn_strip.color = 'yellow' if self.use_stripped else 'lightgray'
        self.update_display()

    def toggle_bbox(self, event):
        self.show_bbox = not self.show_bbox
        self.btn_bbox.color = 'lightgreen' if self.show_bbox else 'lightgray'
        self.update_display()

    def update_display(self):
        self.ax_main.clear()
        self.ax_ortho.clear()
        self.ax_info.clear()
        self.ax_info.axis('off')

        # 1. Main View Render
        slice_img = self.get_slice_data(self.current_volume, self.current_plane, self.current_slice_idx)
        im_main = self.ax_main.imshow(slice_img, cmap='bone', origin='lower')
        mode_str = "Skull-Stripped" if self.use_stripped else "Raw MRI"
        self.ax_main.set_title(f"Main View ({self.current_plane.upper()} Slice #{self.current_slice_idx}) - [{mode_str}]")
        self.ax_main.set_xlabel("X Voxel Dimension")
        self.ax_main.set_ylabel("Y Voxel Dimension")

        # 2. Draw 2D Tumor Bounding Box Overlay
        tumor_in_slice = False
        if self.show_bbox and self.detection_report.get('detected'):
            slice_bboxes = self.detection_report.get('slice_bboxes', {}).get(self.current_plane, {})
            bbox = slice_bboxes.get(self.current_slice_idx, None)
            if bbox:
                tumor_in_slice = True
                bx, by, bw, bh = bbox
                rect = Rectangle(
                    (bx, by), bw, bh,
                    linewidth=2.5, edgecolor='red', facecolor='red', alpha=0.25, linestyle='--'
                )
                self.ax_main.add_patch(rect)
                self.ax_main.text(
                    bx, by + bh + 2, "Tumor BBox",
                    color='red', fontweight='bold', fontsize=10,
                    bbox=dict(boxstyle='square,pad=0.2', facecolor='black', alpha=0.7)
                )

        # 3. Orthogonal View Render
        ortho_img = self.get_orthogonal_slice(self.current_volume, self.current_plane, self.current_slice_idx)
        self.ax_ortho.imshow(ortho_img, cmap='bone', origin='lower')
        self.ax_ortho.set_title("Orthogonal Cross-Section View")

        # 4. Volumetric Statistics & Detection Info Panel
        info_lines = [
            "==========================================",
            " 3D NIfTI BRAIN TUMOR ANALYSIS REPORT",
            " Author: Vipul Kumar (Solorush2021)",
            "==========================================",
            f"Volume Shape      : {self.raw_volume.shape}",
            f"Voxel Spacing     : {self.voxel_spacing[0]:.2f}x{self.voxel_spacing[1]:.2f}x{self.voxel_spacing[2]:.2f} mm",
            f"Skull Stripped    : {'ENABLED' if self.use_stripped else 'DISABLED'}",
            f"Tumor Status      : {'DETECTED' if self.detection_report.get('detected') else 'NORMAL / CLEAN'}"
        ]

        if self.detection_report.get('detected'):
            rep = self.detection_report
            info_lines.extend([
                "------------------------------------------",
                f"3D Bounding Box   : {rep['bbox_3d']}",
                f"Tumor Centroid    : ({rep['centroid'][0]:.1f}, {rep['centroid'][1]:.1f}, {rep['centroid'][2]:.1f})",
                f"Total Voxels      : {rep['voxel_count']} voxels",
                f"Est. Tumor Volume : {rep['volume_cm3']:.3f} cm³ ({rep['volume_mm3']:.1f} mm³)",
                f"Peak Intensity    : {rep['peak_intensity']:.1f}",
                f"Current Slice BBox: {'YES (HIGHLIGHTED)' if tumor_in_slice else 'No Tumor In Slice'}"
            ])
        
        info_text = "\n".join(info_lines)
        self.ax_info.text(
            0.02, 0.95, info_text,
            transform=self.ax_info.transAxes,
            fontsize=9.5, fontfamily='monospace', verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#1e1e1e', edgecolor='#444444', alpha=0.9),
            color='#00ffcc'
        )

        self.fig.canvas.draw_idle()


# ==============================================================================
# SECTION 6: ANIMATION EXPORTER (GIF / MP4 / FRAMES)
# ==============================================================================

def export_slice_animation(
    volume,
    output_path="brain_tumor_animation.gif",
    plane='axial',
    detection_report=None,
    stripped_volume=None,
    fps=10
):
    """
    Exports a slice-by-slice animation sequence with bounding box overlays to GIF or MP4.
    """
    print(f"[NIfTI Visualizer] Exporting slice animation ({plane.upper()} plane) to {output_path}...")
    
    # Ensure headless non-blocking backend for frame generation
    matplotlib.use('Agg', force=True)

    dim_x, dim_y, dim_z = volume.shape
    total_slices = dim_z if plane == 'axial' else (dim_y if plane == 'coronal' else dim_x)

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor('black')

    frames = []
    slice_bboxes = detection_report.get('slice_bboxes', {}).get(plane, {}) if detection_report and detection_report.get('detected') else {}

    for idx in range(total_slices):
        ax.clear()
        if plane == 'axial':
            slice_data = volume[:, :, idx].T
        elif plane == 'coronal':
            slice_data = volume[:, idx, :].T
        else:
            slice_data = volume[idx, :, :].T

        ax.imshow(slice_data, cmap='bone', origin='lower')
        ax.set_title(f"3D Brain Slice ({plane.upper()} #{idx}) - Vipul Kumar", color='white', fontsize=11)
        ax.axis('off')

        # Draw tumor box if present
        bbox = slice_bboxes.get(idx, None)
        if bbox:
            bx, by, bw, bh = bbox
            rect = Rectangle((bx, by), bw, bh, linewidth=2, edgecolor='red', facecolor='red', alpha=0.3, linestyle='--')
            ax.add_patch(rect)
            ax.text(bx, by + bh + 2, "Tumor BBox", color='red', fontsize=9, fontweight='bold')

        fig.canvas.draw()
        
        # Convert matplotlib canvas buffer to PIL Image frame across all Matplotlib versions
        if hasattr(fig.canvas, 'buffer_rgba'):
            buf = np.asarray(fig.canvas.buffer_rgba())
            frame_img = Image.fromarray(buf).convert('RGB')
        elif hasattr(fig.canvas, 'tostring_rgb'):
            image_buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image_buf = image_buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            frame_img = Image.fromarray(image_buf)
        else:
            import io
            buf = io.BytesIO()
            fig.savefig(buf, format='png', facecolor=fig.get_facecolor(), bbox_inches='tight')
            buf.seek(0)
            frame_img = Image.open(buf).convert('RGB')

        frames.append(frame_img)

    plt.close(fig)

    if output_path.lower().endswith('.gif'):
        duration = int(1000 / fps)
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            optimize=False,
            duration=duration,
            loop=0
        )
        print(f"[NIfTI Visualizer] Successfully saved slice animation GIF: {os.path.abspath(output_path)}")
    else:
        # Fallback to PNG sequence if non-GIF extension specified
        base, _ = os.path.splitext(output_path)
        out_dir = base + "_frames"
        os.makedirs(out_dir, exist_ok=True)
        for i, f in enumerate(frames):
            f.save(os.path.join(out_dir, f"frame_{i:03d}.png"))
        print(f"[NIfTI Visualizer] Saved frame sequence to directory: {os.path.abspath(out_dir)}")


# ==============================================================================
# SECTION 7: CLI INTERFACE & ENTRYPOINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="3D NIfTI Brain Slice Visualizer with Skull-Stripping & Tumor Bounding Box Overlays (Vipul Kumar)"
    )
    parser.add_argument("--input", "-i", type=str, help="Path to input 3D NIfTI (.nii, .nii.gz) or DICOM/Image file.")
    parser.add_argument("--demo", action="store_true", help="Run interactive demo mode using synthetic 3D MRI brain volume.")
    parser.add_argument("--mode", choices=['matplotlib', 'ascii', 'animate_ascii'], default='matplotlib', help="Visualization render mode.")
    parser.add_argument("--plane", choices=['axial', 'coronal', 'sagittal'], default='axial', help="Anatomical viewing plane.")
    parser.add_argument("--strip-skull", action="store_true", help="Perform simulated 3D skull-stripping prior to visualization.")
    parser.add_argument("--export-gif", type=str, help="Export slice-by-slice animation to GIF file path.")
    parser.add_argument("--save-nifti", type=str, help="Save synthetic or processed volume as .nii.gz file.")
    parser.add_argument("--ascii-width", type=int, default=70, help="Terminal ASCII rendering grid width.")
    parser.add_argument("--ascii-height", type=int, default=35, help="Terminal ASCII rendering grid height.")

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("      3D NIfTI BRAIN SLICE VISUALIZER & SKULL-STRIPPING SUITE")
    print("      Author / Developer: Vipul Kumar (Solorush2021)")
    print("=" * 80 + "\n")

    volume = None
    voxel_spacing = (1.0, 1.0, 1.5)

    if args.demo or not args.input:
        print("[NIfTI Visualizer] Initializing Synthetic 3D MRI Brain Volume (T2-FLAIR)...")
        volume, affine = generate_synthetic_brain_volume(
            shape=(128, 128, 64),
            voxel_spacing=voxel_spacing,
            add_tumor=True,
            output_path=args.save_nifti if args.save_nifti else None
        )
    else:
        print(f"[NIfTI Visualizer] Loading volume: {args.input}")
        volume, voxel_spacing, meta = load_medical_volume(args.input)
        print(f"[NIfTI Visualizer] Loaded volume shape: {volume.shape}, Format: {meta['format']}")

    # Perform Simulated Skull-Stripping
    print("[NIfTI Visualizer] Executing 3D morphological skull-stripping algorithm...")
    stripped_volume, brain_mask = simulate_skull_stripping(volume)

    # Detect Tumor & Bounding Boxes
    print("[NIfTI Visualizer] Extracting hyperintense tumor regions & 3D bounding boxes...")
    detection_report = detect_tumor_bounding_boxes(
        volume,
        brain_mask=brain_mask,
        voxel_spacing=voxel_spacing
    )

    if detection_report.get('detected'):
        rep = detection_report
        print(f"\n[Tumor Detection] POSITIVE - Tumor Identified!")
        print(f" -> 3D Bounding Box (X, Y, Z) : {rep['bbox_3d']}")
        print(f" -> Tumor Centroid           : ({rep['centroid'][0]:.1f}, {rep['centroid'][1]:.1f}, {rep['centroid'][2]:.1f})")
        print(f" -> Est. Volume              : {rep['volume_cm3']:.3f} cm³ ({rep['volume_mm3']:.1f} mm³)")
    else:
        print(f"\n[Tumor Detection] NEGATIVE - {detection_report.get('msg')}")

    # Export Animation GIF if requested
    if args.export_gif:
        export_slice_animation(
            volume=stripped_volume if args.strip_skull else volume,
            output_path=args.export_gif,
            plane=args.plane,
            detection_report=detection_report,
            stripped_volume=stripped_volume
        )

    # Render Mode Execution
    if args.mode == 'ascii':
        print(f"\n--- TERMINAL ASCII RENDER ({args.plane.upper()} PLANE) ---")
        dim_z = volume.shape[2] if args.plane == 'axial' else (volume.shape[1] if args.plane == 'coronal' else volume.shape[0])
        mid_idx = dim_z // 2

        if args.plane == 'axial':
            slice_data = volume[:, :, mid_idx]
        elif args.plane == 'coronal':
            slice_data = volume[:, mid_idx, :]
        else:
            slice_data = volume[mid_idx, :, :]

        bbox_2d = detection_report.get('slice_bboxes', {}).get(args.plane, {}).get(mid_idx, None)

        ascii_out = render_ascii_slice(
            slice_data,
            bbox_2d=bbox_2d,
            width=args.ascii_width,
            height=args.ascii_height,
            color_ansi=True
        )
        print(f"Slice Index: #{mid_idx} | Plane: {args.plane.upper()}")
        print(ascii_out)

    elif args.mode == 'animate_ascii':
        play_ascii_terminal_animation(
            volume=stripped_volume if args.strip_skull else volume,
            detection_report=detection_report,
            plane=args.plane,
            ascii_width=args.ascii_width,
            ascii_height=args.ascii_height
        )

    elif args.mode == 'matplotlib':
        print("\n[NIfTI Visualizer] Launching Interactive Matplotlib Slice Viewer...")
        # Check if headless / non-interactive environment
        backend = matplotlib.get_backend()
        if 'Agg' in backend:
            print("[NIfTI Visualizer] Headless environment detected. Saving frame preview...")
            export_slice_animation(
                volume=volume,
                output_path="nifti_slice_preview.gif",
                plane=args.plane,
                detection_report=detection_report
            )
        else:
            viz = InteractiveNiftiVisualizer(
                raw_volume=volume,
                stripped_volume=stripped_volume,
                detection_report=detection_report,
                voxel_spacing=voxel_spacing
            )
            plt.show()

    print("\n[NIfTI Visualizer] Completed successfully.")


if __name__ == "__main__":
    main()
