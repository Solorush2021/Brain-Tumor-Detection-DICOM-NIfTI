# 🧠 Brain Tumor Detection & Clinical DICOM/NIfTI Medical AI Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00.svg)](https://tensorflow.org)
[![PyDicom & NiBabel](https://img.shields.io/badge/Medical--AI-DICOM%20%7C%20NIfTI-green.svg)](MEDICAL_IMAGING_GUIDE.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

An end-to-end Deep Learning & Clinical Medical Imaging framework designed for **Automated Brain Tumor Detection, DICOM Ingestion, NIfTI Volume Processing, and Convolutional Neural Network (CNN) Classification**.

---

## 🌟 Key Highlights & Enhancements

* **🏥 Full DICOM (`.dcm`) & NIfTI (`.nii` / `.nii.gz`) Support:** Direct ingestion of hospital DICOM metadata headers (Patient ID, Modality, Slice Thickness, Pixel Spacing) and research 3D brain volumes.
* **🔬 Clinical AI Preprocessing:** Includes Crop-to-Brain (Skull Stripping simulation), Intensity Normalization, Windowing (W/L), and Isotropic Resampling routines.
* **⚡ Enhanced CNN Architecture:** Optimized Convolutional Neural Network trained with Data Augmentation to prevent overfitting and resolve data imbalance issues.
* **📚 Integrated Clinical AI Terminology:** Comprehensive documentation covering medical scan standards (DICOM, NIfTI, PACS, T2-FLAIR, Dice Score, Radiomics).

---

## 🧠 Medical Imaging Glossary (Core Concepts)

| Term | Format / Concept | Clinical & ML Role |
| :--- | :--- | :--- |
| **DICOM (`.dcm`)** | Hospital Scan Standard | `.jpg` for medical scans. Contains pixel data + patient metadata (Age, Modality, Slice Thickness). |
| **NIfTI (`.nii` / `.nii.gz`)** | Research 3D Volume | `.npy` for 3D brain scans. Standard research format for fMRI/MRI volumes. We convert DICOM → NIfTI to train ML models. |
| **PACS** | Hospital Server System | Picture Archiving and Communication System where DICOM studies are stored and retrieved. |
| **T2-FLAIR MRI** | Pulse Sequence | Suppresses fluid (CSF) signals to highlight hyperintense tumor tissue and edema regions. |
| **Skull Stripping** | Preprocessing | Isolating intracranial brain volume by stripping away scalp and skull tissue. |

👉 **Read the full [Medical Imaging & Clinical AI Guide](MEDICAL_IMAGING_GUIDE.md)** for detailed coverage of 10+ clinical AI standards.

---

## 🏗️ Architecture & Pipeline Flow

```
[ Hospital Scan / Kaggle Dataset ]
                │
                ▼
  [ DICOM (.dcm) / NIfTI (.nii.gz) Parsing ]
                │  (Extract Metadata: Modality, Pixel Spacing, Patient ID)
                ▼
  [ Crop Brain Region & Normalization ]
                │  (Isolate Intracranial Volume, Scale Pixels 0-1)
                ▼
    [ Data Augmentation Pipeline ]
                │  (Rotate, Flip, Shear -> Expanded to 2,065 Samples)
                ▼
  [ Custom 2D/3D Convolutional Neural Network ]
                │  (ZeroPadding -> Conv2D -> BatchNormalization -> ReLU -> MaxPool -> Dense)
                ▼
     [ Evaluation & Metrics ]
                │  (Accuracy: 89%, F1-Score: 0.88)
```

---

## 📊 Dataset & Augmentation

The dataset consists of Brain MRI images categorized into `yes` (tumorous) and `no` (non-tumorous):
* **Original Data:** 253 MRI images (155 positive, 98 negative).
* **Augmented Data:** Expanded to **2,065 MRI images** (1,085 positive, 980 negative) to tackle class imbalance and improve generalization.

---

## 🚀 Getting Started

### 1. Clone Repository & Install Dependencies

```bash
git clone https://github.com/Solorush2021/Brain-Tumor-Detection-DICOM-NIfTI.git
cd Brain-Tumor-Detection-DICOM-NIfTI
pip install -r requirements.txt
```

### 2. Run Medical DICOM/NIfTI Conversion Pipeline

```bash
python medical_pipeline.py
```

### 3. Model Inference & Training

Launch the Jupyter Notebooks:
* `Brain Tumor Detection.ipynb` - Model training, evaluation, and confusion matrix.
* `Data Augmentation.ipynb` - Data augmentation pipeline.

```python
from tensorflow.keras.models import load_model

# Load pre-trained best weights
model = load_model('models/cnn-parameters-improvement-23-0.91.model')
```

---

## 📈 Model Performance

| Dataset Split | Accuracy | F1-Score |
| :--- | :--- | :--- |
| **Validation Set** | **91.0%** | **0.91** |
| **Test Set** | **89.0%** | **0.88** |

---

## 👤 Author & Maintainer

* **Vipul Kumar** ([GitHub: Solorush2021](https://github.com/Solorush2021) | [LinkedIn](https://linkedin.com/in/vipulkumar-ai))
* Original reference base: [MohamedAliHabib/Brain-Tumor-Detection](https://github.com/MohamedAliHabib/Brain-Tumor-Detection)

---
*Distributed under the Apache 2.0 License.*
