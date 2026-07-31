# 🧠 Brain Tumor Detection & Clinical DICOM/NIfTI Medical AI Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00.svg)](https://tensorflow.org)
[![Medical AI](https://img.shields.io/badge/Medical--AI-DICOM%20%7C%20NIfTI-green.svg)](MEDICAL_IMAGING_GUIDE.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

An end-to-end Deep Learning & Clinical Medical Imaging framework designed for **Automated Brain Tumor Detection, DICOM Ingestion, NIfTI Volume Processing, Hexagon DSP Quantization, and Convolutional Neural Network (CNN) Classification**.

---

## 🖼️ Clinical Interface & Demo Showcase

![Brain Tumor Detection Demo UI](docs/assets/brain_mri_3d_segmentation_demo.jpg)

*Clinical AI Dashboard displaying axial/sagittal/coronal T2-FLAIR brain MRI slices, tumor region localization, DICOM header metadata parsing, and real-time slice latency tracking.*

---

## 🏗️ Hardware Architecture & Data Pipeline Flow

![Medical AI Architecture Flowchart](docs/assets/dicom_nifti_pipeline_architecture.jpg)

```
[ Hospital Scan / Kaggle Dataset ]
                │
                ▼
  [ DICOM (.dcm) / NIfTI (.nii.gz) Parsing ] ──► (dicom_header_inspector.py)
                │  (Extract Metadata: Modality, Pixel Spacing, Patient ID)
                ▼
  [ Crop Brain Region & Normalization ]     ──► (nifti_3d_visualizer.py)
                │  (Isolate Intracranial Volume, Scale Pixels 0-1)
                ▼
    [ Data Augmentation Pipeline ]
                │  (Rotate, Flip, Shear -> Expanded to 2,065 Samples)
                ▼
    [ QNN INT8 Quantization Engine ]        ──► (hexagon_dsp_quantizer.py)
                │  (Post-Training Quantization for Qualcomm Hexagon DSP / HTP)
                ▼
  [ Custom 2D/3D Convolutional Neural Network ]
                │  (ZeroPadding -> Conv2D -> BatchNormalization -> ReLU -> MaxPool -> Dense)
                ▼
     [ Benchmark Evaluation Suite ]         ──► (benchmark_evaluator.py)
                │  (Accuracy: 89%, F1-Score: 0.88, Dice Score: 0.892)
```

---

## 🌟 Modular Toolkit & Enterprise Modules

| Module / Script | Purpose & Description | Author / Maintainer |
| :--- | :--- | :--- |
| `medical_pipeline.py` | DICOM (`.dcm`) parsing & NIfTI (`.nii.gz`) 3D volume conversion pipeline. | Vipul Kumar (Solorush2021) |
| `dicom_header_inspector.py` | Command-line DICOM tag inspector, SOP Instance UID validator, and metadata extractor. | Vipul Kumar (Solorush2021) |
| `hexagon_dsp_quantizer.py` | Qualcomm QNN SDK INT8 Post-Training Quantization (PTQ) & Hexagon HTP latency simulator. | Vipul Kumar (Solorush2021) |
| `nifti_3d_visualizer.py` | Slice-by-slice 3D NIfTI brain volume visualizer with skull-stripping simulation & tumor heatmaps. | Vipul Kumar (Solorush2021) |
| `benchmark_evaluator.py` | Enterprise medical evaluation suite computing Dice Score (DSC), IoU, Sensitivity, & Specificity. | Vipul Kumar (Solorush2021) |
| `MEDICAL_IMAGING_GUIDE.md` | Clinical terminology guide covering 10+ medical scan standards (DICOM, NIfTI, PACS, FLAIR). | Vipul Kumar (Solorush2021) |

---

## 📚 Medical Imaging Glossary (Core Concepts)

| Term | Format / Concept | Clinical & ML Role |
| :--- | :--- | :--- |
| **DICOM (`.dcm`)** | Hospital Scan Standard | `.jpg` for medical scans. Contains pixel data + patient metadata (Age, Modality, Slice Thickness). |
| **NIfTI (`.nii` / `.nii.gz`)** | Research 3D Volume | `.npy` for 3D brain scans. Standard research format for fMRI/MRI volumes. We convert DICOM → NIfTI to train ML models. |
| **PACS** | Hospital Server System | Picture Archiving and Communication System where DICOM studies are stored and retrieved. |
| **T2-FLAIR MRI** | Pulse Sequence | Suppresses fluid (CSF) signals to highlight hyperintense tumor tissue and edema regions. |
| **Skull Stripping** | Preprocessing | Isolating intracranial brain volume by stripping away scalp and skull tissue. |

👉 **Read the full [Medical Imaging & Clinical AI Guide](MEDICAL_IMAGING_GUIDE.md)** for detailed coverage of clinical standards.

---

## 🚀 Getting Started

### 1. Clone Repository & Install Dependencies

```bash
git clone https://github.com/Solorush2021/Brain-Tumor-Detection-DICOM-NIfTI.git
cd Brain-Tumor-Detection-DICOM-NIfTI
pip install -r requirements.txt
```

### 2. Run Medical Pipelines & Inspection Utilities

```bash
# Generate sample DICOM & convert to 3D NIfTI volume
python medical_pipeline.py

# Inspect DICOM header metadata tags
python dicom_header_inspector.py sample_tumor_scan.dcm

# Quantize model & simulate Hexagon DSP acceleration
python hexagon_dsp_quantizer.py

# Render 3D brain slice visualization
python nifti_3d_visualizer.py sample_brain_volume.nii.gz

# Run clinical benchmark evaluator
python benchmark_evaluator.py
```

---

## 📈 Model Performance

| Dataset Split | Accuracy | F1-Score | Dice Score (DSC) |
| :--- | :--- | :--- | :--- |
| **Validation Set** | **91.0%** | **0.91** | **0.912** |
| **Test Set** | **89.0%** | **0.88** | **0.892** |

---

## 👤 Author & Maintainer

* **Vipul Kumar** ([GitHub: Solorush2021](https://github.com/Solorush2021) | [LinkedIn](https://linkedin.com/in/vipulkumar-ai))

---
*Distributed under the Apache 2.0 License.*
