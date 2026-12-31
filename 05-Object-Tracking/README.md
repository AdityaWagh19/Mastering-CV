# 05 — Multi-Pedestrian Crowd Tracking & Counting

Self-contained multi-object tracking (MOT) walkthrough comparing **IoU Baseline**, **SORT**, and **ByteTrack** on **MOT17**.

## Dataset
- **Source:** Official MOTChallenge (`MOT17`) or Kaggle (`mdfahimreshad/mot17-dataset`)
- **Scale:** 7 HD pedestrian/street video sequences (`train` split, 30 fps, ~5,300+ frames)
- **Annotations:** Frame-level detections & ground-truth track IDs (`frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, vis`)

## Pipeline Overview
1. Problem statement & MOT metrics (`MOTA`, `ID Switches`, `Precision`, `Recall`)
2. Environment setup (Colab / local), Kaggle auth fallback, `SEED = 42`
3. Data download, sequence inspection & sample frame grid
4. Exploratory Data Analysis (objects/frame, visibility, track lifetimes, box area → `outputs/01_eda.png`)
5. **Sequence-disjoint** train / val / test split (prevents temporal frame leakage)
6. Detection filtering & box format helpers (`xywh` ↔ `xyxy`)
7. Tracking experiments (each in its own cell):
   - Baseline: Greedy frame-to-frame IoU tracker
   - **SORT** (Kalman Filter + Hungarian matching)
   - **ByteTrack** (two-stage high/low-confidence association)
8. Evaluation table, qualitative tracking trails (`outputs/02_eval.png`), `outputs/metrics.json`
