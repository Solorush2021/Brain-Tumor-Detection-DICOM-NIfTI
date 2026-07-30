# Medical AI & Clinical Imaging Terms (DICOM / NIfTI / PACS)

This repository includes a comprehensive clinical AI dataset ingest pipeline supporting standard hospital and research image formats.

## 🏥 Clinical & Medical Imaging Terminology Glossary

| Term | Medical / Clinical Meaning | Engineering / ML Function |
| :--- | :--- | :--- |
| **DICOM (`.dcm`)** | **Digital Imaging and Communications in Medicine:** The universal hospital file format for X-ray, CT, and MRI scans. | Encapsulates raw 2D/3D pixel arrays alongside a header containing Patient ID, Modality (MR/CT), Slice Thickness, Pixel Spacing, and Device Metadata. |
| **NIfTI (`.nii` / `.nii.gz`)** | **Neuroimaging Informatics Technology Initiative:** Standard research format for 3D/4D brain volumes (fMRI, T1w/T2w/FLAIR MRI). | The `.npy` equivalent for 3D volumetric medical data. Converted from hospital DICOM slices to train 3D CNNs (UNet/VNet). |
| **PACS / DICOMweb** | **Picture Archiving and Communication System:** Centralized hospital server network storing medical imaging. | Ingestion endpoints (QIDO-RS / WADO-RS REST APIs) where ML models stream live DICOM studies for real-time inference. |
| **T2-FLAIR MRI** | **Fluid-Attenuated Inversion Recovery:** MRI pulse sequence that suppresses CSF (fluid) signal to highlight lesions/tumors. | Primary contrast sequence for brain tumor segmentation, making edema and hyperintense tumor tissue clearly visible. |
| **HU (Hounsfield Units)** | **Quantitative Radiodensity Scale:** Standardized CT density scale (Water=0, Air=-1000, Bone=+1000). | Used for intensity normalization and windowing (W/L) prior to feeding tensors into neural networks. |
| **Skull Stripping** | **Intracranial Volume Extraction:** Removing non-brain tissues (scalp, skull, dura) from head scans. | Preprocessing step that eliminates non-relevant features to prevent model shortcut learning on scalp boundaries. |
| **Isotropic Resampling** | **Voxel Spacing Normalization:** Converting non-uniform slice thickness (`spacing_x, spacing_y, spacing_z`) to 1x1x1 mm³. | Ensures spatial orientation consistency when 3D CNN filters convolve across anisotropic medical scans. |
| **Windowing (W/L)** | **Window Width & Window Level Adjustments:** Mapping high bit-depth (12-bit/16-bit) DICOM values to 8-bit display ranges. | Adjusts contrast around specific tissue densities (e.g., soft tissue vs. bone) to maximize feature resolution. |
| **Dice Similarity Coefficient (DSC)** | **Volumetric Overlap Metric:** Standard evaluation score for medical image segmentation ($2\|A \cap B\| / (\|A\| + \|B\|)$). | Measures precision of predicted 3D tumor segmentation masks against expert radiologist ground truth. |
| **MONAI** | **Medical Open Network for AI:** Healthcare-focused PyTorch domain framework for medical imaging pipelines. | Offers specialized medical transformations, spatial augmentations, and 3D network architectures (UNETR/DynUNet). |
| **Radiomics** | **Quantitative Biomarker Extraction:** Mining minable high-dimensional feature data (texture, shape, intensity) from medical images. | Combines deep learning latent features with traditional handcrafted clinical biomarkers to predict patient outcomes. |
| **B-Matrix / Diffusion MRI** | **Diffusion Weighted Imaging (DWI) & ADC Maps:** Measuring microscopic water molecule motion in biological tissue. | Identifies cellular density changes, acute ischemia, and high-grade tumor hyper-cellularity. |

---

## 🔄 DICOM → NIfTI → ML Preprocessing Workflow

```
[ Hospital PACS Server ] 
         │ (DICOM .dcm Stream)
         ▼
[ DICOM Header Extraction ] ──► Extracts: Patient ID, Modality (MR), Slice Thickness, Pixel Spacing
         │
         ▼
[ DICOM -> NIfTI Conversion ] ──► Aggregates 2D Slices -> Isotropic 3D Volume (.nii.gz)
         │
         ▼
[ Skull Stripping & Resampling ] ──► Normalizes to 1x1x1 mm³ Isotropic Voxels
         │
         ▼
[ Windowing & Normalization ] ──► Scales Pixel Intensity [0.0, 1.0]
         │
         ▼
[ 2D/3D CNN Ingestion ] ──► Binary Classification & Tumor Mask Segmentation
```

---

## 👤 Author & Maintainer

* **Vipul Kumar (Solorush2021)** ([GitHub](https://github.com/Solorush2021) | [LinkedIn](https://linkedin.com/in/vipulkumar-ai))
