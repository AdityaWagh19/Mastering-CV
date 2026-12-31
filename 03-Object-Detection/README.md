# 03 — Aerial Small-Object & Urban Traffic Detection

Self-contained object detection walkthrough comparing **Faster R-CNN** (two-stage) and **YOLOv8** (one-stage) on **VisDrone2019-DET**.

## Dataset
- **Source:** Ultralytics built-in VisDrone download / Kaggle (`banuprasadb/visdrone-dataset`)
- **Scale:** 6,471 train / 548 val / 1,610 test drone-captured urban images across 10 object classes
- **Annotations:** Bounding boxes with class ID, truncation & occlusion flags (converted cleanly to YOLO & PyTorch formats)

## Pipeline Overview
1. Problem statement & detection metrics (`mAP@0.5`, `mAP@0.5:0.95`, inference FPS)
2. Environment setup (Colab / local), Kaggle auth fallback, `SEED = 42`
3. Data download & inspection
4. Exploratory Data Analysis (class counts, box size/aspect ratios, overlays → `outputs/01_eda.png`)
5. Official train / val / test split preservation
6. Format conversion (VisDrone ↔ YOLO / torchvision dict) & augmentations
7. Model training & inference (each in its own cell):
   - Baseline: Pretrained `Faster R-CNN ResNet50-FPN` inference
   - Fine-tuned `Faster R-CNN ResNet50-FPN`
   - Fine-tuned `YOLOv8n` (`ultralytics`)
8. Comparison chart, qualitative detection overlays (`outputs/02_eval.png`), `outputs/metrics.json`
