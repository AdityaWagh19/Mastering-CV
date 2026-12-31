# 04 — Automated Colonoscopy Polyp Segmentation

Self-contained semantic (**U-Net**) and instance (**Mask R-CNN**) segmentation walkthrough on **Kvasir-SEG**.

## Dataset
- **Source:** Official Simula Research Lab release (`https://datasets.simula.no/downloads/kvasir-seg.zip`)
- **Scale:** 1,000 high-resolution colonoscopy RGB images (~46 MB)
- **Annotations:** Pixel-accurate binary polyp masks (connected components derive instance masks for Mask R-CNN)

## Pipeline Overview
1. Problem statement & metrics (`Dice`, `IoU`)
2. Environment setup (Colab / local), device selection, `SEED = 42`
3. Direct official download & sample inspection grid
4. Exploratory Data Analysis (mask coverage, polyp count, resolution/aspect ratio → `outputs/01_eda.png`)
5. Stratified train / val / test split (by mask area quartile)
6. Preprocessing & Albumentations geometric/photometric augmentations
7. Model training & comparison (each in its own cell):
   - Baseline: Simple threshold / color-based segmentation baseline
   - **U-Net** (semantic segmentation with BCE + Dice loss)
   - **Mask R-CNN** (instance segmentation using derived connected-component masks)
8. Evaluation comparison, qualitative mask overlays (`outputs/02_eval.png`), `outputs/metrics.json`, lightweight checkpoint in `models/`
