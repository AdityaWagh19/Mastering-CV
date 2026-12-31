# 02 — Satellite Land-Use & Land-Cover Classification

Self-contained PyTorch & `timm` image classification walkthrough on **EuroSAT (RGB)**.

## Dataset
- **Source:** `torchvision.datasets.EuroSAT` (Sentinel-2 satellite imagery, zero-auth download)
- **Scale:** 27,000 RGB images (64 × 64 px), 10 land-use/land-cover classes
- **Annotations:** Image-level class labels

## Pipeline Overview
1. Problem statement & evaluation metrics (Accuracy, Macro F1, Top-3 Accuracy)
2. Environment setup (Colab / local), device selection (`cuda` / `cpu`), `SEED = 42`
3. Data download & inspection
4. Exploratory Data Analysis (class balance, RGB stats, sample grid → `outputs/01_eda.png`)
5. Stratified train / val / test split (70 / 15 / 15)
6. Preprocessing & data augmentations (`torchvision.transforms`)
7. Model training & comparison (each in its own cell):
   - Baseline: Simple 3-block CNN
   - `ResNet-18` (transfer learning)
   - `EfficientNet-B0` (transfer learning)
   - `ViT-Tiny` (`vit_tiny_patch16_224` via `timm`)
8. Confusion matrix, qualitative predictions (`outputs/02_eval.png`), `outputs/metrics.json`, lightweight checkpoint in `models/`
