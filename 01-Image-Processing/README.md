# 01 — Industrial Steel Surface Defect Inspection Pipeline

Self-contained OpenCV & classical computer vision walkthrough using the **NEU Surface Defect Database (NEU-DET)**.

## Dataset
- **Source:** Kaggle (`kaustubhdikshit/neu-surface-defect-database`)
- **Scale:** 1,800 grayscale hot-rolled steel strip images (200 × 200 px, 6 defect classes)
- **Annotations:** Class labels + Pascal VOC XML bounding boxes

## Pipeline Overview
1. Problem statement & inspection metrics
2. Environment setup (local Jupyter / Google Colab), Kaggle auth, `SEED = 42`
3. Data download, XML parsing & sample inspection grid
4. Exploratory Data Analysis (class counts, box area, intensity stats, overlays → `outputs/01_eda.png`)
5. Stratified train / val / test split
6. Preprocessing & OpenCV enhancement (grayscale normalization, CLAHE)
7. Classical vision experiments (each in its own cell):
   - Baseline: Otsu thresholding + contours
   - Denoising filters: Gaussian vs. Median vs. Bilateral (PSNR & SSIM)
   - Edge detectors: Sobel vs. Laplacian vs. Canny (F1 against bbox edges & localization IoU)
   - Morphological defect localization + contour filtering
8. Evaluation, qualitative comparison (`outputs/02_eval.png`), `outputs/metrics.json`

## Quick Start
```bash
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

For Kaggle downloads, set `KAGGLE_API_TOKEN` or place `kaggle.json` / `access_token` in `~/.kaggle/`. On Google Colab, the notebook prompts to upload `kaggle.json` if no token is configured.
