# 06 — End-to-End Receipt Parsing & Key-Value Extraction

Self-contained OCR and Document AI walkthrough using **CORD-v2 (Consolidated Receipt Dataset)**.

## Dataset
- **Source:** Hugging Face `naver-clova-ix/cord-v2` (zero-auth streaming/download)
- **Scale:** 1,000 real-world receipt images (800 train / 100 val / 100 test)
- **Annotations:** Word-level polygon/quad boxes, OCR transcripts, and structured hierarchical JSON (`menu.nm`, `menu.price`, `sub_total`, `total`)

## Pipeline Overview
1. Problem statement & Document AI metrics (`CER`, `WER`, field-level `F1`)
2. Environment setup (Colab / local), device selection, `SEED = 42`
3. Hugging Face dataset loading & receipt inspection grid
4. Exploratory Data Analysis (aspect ratio, word count, entity category frequency → `outputs/01_eda.png`)
5. Official train / val / test split verification
6. Document preprocessing (grayscale, adaptive thresholding, contrast normalization)
7. Modular Document AI pipeline (each stage in its own cell):
   - Baseline: Raw full-image OCR (`EasyOCR` recognition)
   - **Text Detection** (bounding-box / polygon region detection)
   - **Text Recognition** (crop-level & full-page transcript evaluation: CER / WER)
   - **Key-Value Extraction** (structured parsing for `total`, `subtotal`, `cash`, line items)
8. Evaluation summary, qualitative OCR overlay (`outputs/02_eval.png`), `outputs/metrics.json`
