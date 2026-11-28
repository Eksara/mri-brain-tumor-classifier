# Brain Tumor Detection from MRI Scans (DenseNet121)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Contour%20Cropping-green)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-yellow)

A deep learning pipeline for binary brain tumor classification (`Tumor` vs. `No Tumor`) from cranial MRI scans. Built with **DenseNet121** transfer learning, **OpenCV brain-contour cropping**, two-stage fine-tuning, and **Test-Time Augmentation (TTA)** to achieve strong generalization on a small medical imaging dataset (**0.9323 ROC-AUC**).

---

## Key Features

* **Brain-Contour Cropping (OpenCV):** Automatically detects the largest external brain contour (`threshold=15` with morphological filtering) to strip excess black margins while preserving low-intensity cortical tissue.
* **Duplicate-Safe Stratified Loading:** Pulls directly from the clean `brain_tumor_dataset/` directory via `kagglehub`, preserving the 61% / 39% class distribution across an 80/20 train-validation split with balanced class weights.
* **Leak-Free In-Model Preprocessing:** Applies random horizontal flips, rotation, zoom, and contrast jitter on raw `[0, 255]` tensors *before* rescaling and ImageNet normalization.
* **Two-Stage Transfer Learning:**
  1. **Stage 1 (Head Warmup):** Freezes the ImageNet-pretrained `DenseNet121` backbone and trains a regularized classification head (`Dropout` + `Dense(128)`) with Adam (`lr=1e-3`).
  2. **Stage 2 (Fine-Tuning):** Unfreezes the top 40 convolutional layers at a low learning rate (`lr=3e-5`) with `BatchNormalization` layers locked and `val_auc` early stopping.
* **Test-Time Augmentation & Threshold Calibration:** Averages predictions across original and horizontally flipped views and selects the optimal classification cutoff (`0.325`) using Youden's J statistic.

---

## Dataset

Uses the [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) dataset downloaded automatically via `kagglehub`:

| Class Folder | Label | Total Scans | Share |
| :--- | :---: | :---: | :---: |
| `yes/` | Tumor (`1`) | 155 | 61.3% |
| `no/` | No Tumor (`0`) | 98 | 38.7% |
| **Total** | | **253** | **100%** |

---

## Validation Performance

Evaluated on a stratified 20% holdout set (51 MRI scans) with Test-Time Augmentation (`threshold = 0.325`):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **No Tumor (0)** | 0.89 | 0.80 | 0.84 | 20 |
| **Tumor (1)** | 0.88 | 0.94 | 0.91 | 31 |
| **Overall Accuracy** | | | **0.88** | **51** |
| **ROC-AUC Score** | | | **0.9323** | **51** |

---

## Getting Started (Google Colab)

1. Open a new notebook in **Google Colab** and enable GPU acceleration (**Runtime -> Change runtime type -> T4 GPU**).
2. Install dependencies if running outside Colab:
   ```bash
   pip install tensorflow opencv-python-headless scikit-learn matplotlib kagglehub
