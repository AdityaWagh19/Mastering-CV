# 07 — In-the-Wild Face Verification & Embedding Matching

Self-contained face recognition walkthrough using **LFW (Labeled Faces in the Wild)** official verification pairs.

## Dataset
- **Source:** `sklearn.datasets.fetch_lfw_pairs` (official LFW benchmark, zero-auth download)
- **Scale:** 13,233 in-the-wild face images across 5,749 identities; official matched/mismatched verification pairs
- **Annotations:** Binary same-identity labels (identity-disjoint dev/test splits)

## Pipeline Overview
1. Problem statement & biometric metrics (`ROC-AUC`, `EER`, `Accuracy`, `TAR@FAR=1%`)
2. Environment setup (Colab / local), device selection, `SEED = 42`
3. LFW download & sample pair inspection grid
4. Exploratory Data Analysis (pair balance, intensity/contrast distributions → `outputs/01_eda.png`)
5. **Identity-disjoint** train / test official pairs verification
6. Preprocessing & face alignment transforms
7. Modular recognition pipeline (each stage in its own cell):
   - Baseline: Raw flattened-pixel cosine similarity
   - **Face Detection & Alignment** (`MTCNN` via `facenet-pytorch`)
   - **Deep Embedding Extraction** (`InceptionResnetV1` pretrained on VGGFace2)
   - **Matching & Threshold Calibration** (cosine similarity, optimal threshold, ROC/EER)
8. Evaluation curves, qualitative match/mismatch grid (`outputs/02_eval.png`), `outputs/metrics.json`
