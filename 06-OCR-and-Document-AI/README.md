# 06 — End-to-End Receipt Parsing & Key-Value Extraction

An end-to-end Document AI pipeline performs **text detection → OCR recognition → structured key-value extraction** on real-world receipts.
This module uses **CORD-v2** (1,000 receipt images, 800 train / 100 val / 100 test) streamed directly from Hugging Face (`naver-clova-ix/cord-v2`).
Headline benchmark results (30 CORD-v2 test receipts on GTX 1650): **CLAHE + EasyOCR** lowers **CER from 0.2647 → 0.2206 (−16.7%)** and **WER from 0.6731 → 0.5439 (−19.2%)**; rule-based `total_price` extraction scores **20.69% Exact Match** (highlighting cascading OCR errors).

---

## 1. Dataset Card

| Attribute | Detail |
| :--- | :--- |
| **Dataset** | CORD-v2 (Consolidated Receipt Dataset for Post-OCR Parsing) |
| **Source** | Hugging Face `naver-clova-ix/cord-v2` (zero-auth download) |
| **Scale & Splits** | Official splits: 800 Train / 100 Val / 100 Test (notebook evaluates configurable subset on CPU) |
| **Image Specs** | Variable portrait RGB photos of thermal receipts |
| **Annotations** | Quad/polygon word boxes, OCR text transcripts, and hierarchical JSON (`gt_parse`: `menu.nm`, `menu.price`, `sub_total`, `total.total_price`, etc.) |
| **Key Visual Challenges** | Crumpled/tilted thermal paper; faded low-contrast dot-matrix ink; dense numeric columns; multi-line item descriptions; shadows and camera skew |

---

## 2. Theoretical Foundations

### 2.0 Overview

Document AI transforms unstructured document images into structured JSON records through three sequential stages:
1. **Text Detection:** Localizes polygons or bounding boxes around text lines/words.
2. **Text Recognition (OCR):** Converts each cropped text region into character strings.
3. **Information Extraction (KIE):** Maps raw strings and spatial layout coordinates to semantic fields (e.g., `total_price`, `subtotal`, `item_name`).

### 2.1 Stage 1: Text Detection (CRAFT / DBNet / EAST Overview)

- **CRAFT (Character Region Awareness for Text):** Used inside `EasyOCR` — predicts character-level region and affinity heatmaps to trace curved, tilted, or irregularly spaced text.
- **DBNet (Differentiable Binarization):** Integrates adaptive thresholding directly into the segmentation network, giving fast, sharp polygon boxes.
- **EAST (Efficient and Accurate Scene Text):** Single-stage dense predictor outputting rotated rectangles/quads directly.

### 2.2 Stage 2: Text Recognition (CRNN + CTC Loss vs. TrOCR)

- **CRNN + CTC Loss:** Pairs a CNN feature extractor with a bidirectional LSTM/GRU sequence model trained via **Connectionist Temporal Classification (CTC)** loss, which aligns variable-length visual frames to text strings without per-character box labels.
- **TrOCR:** End-to-end Transformer encoder (ViT/DeiT) + autoregressive text decoder (RoBERTa), achieving strong accuracy on handwritten and degraded scans at higher compute cost.

### 2.3 Stage 3: Key-Value Extraction (Rule-Based vs. Layout-Aware Transformers)

- **Regex / Reading-Order Rules (Notebook Implementation):** Sorts OCR tokens top-to-bottom, locates anchor keywords (`total`, `grand total`, `amount due`), and extracts nearby currency values. Zero training required, fast, interpretable.
- **LayoutLM / Donut (Syllabus Overview):**
  - **LayoutLM:** Fuses text tokens, 2D bounding-box positional embeddings, and visual features inside a BERT-style Transformer for BIO-tagged entity extraction.
  - **Donut (Document Understanding Transformer):** OCR-free end-to-end vision-encoder → text-decoder generating structured JSON directly from image pixels (eliminating cascading OCR errors).

### 2.4 Evaluation Metrics (CER, WER & Exact-Match Field F1)

$$\text{CER} = \frac{d_{\text{Lev}}(\hat{s}, s)}{|s|}, \qquad \text{WER} = \frac{d_{\text{Lev}}(\hat{w}, w)}{|w|}$$

where $d_{\text{Lev}}$ is Levenshtein edit distance (insertions + deletions + substitutions). Downstream extraction is scored by **Exact-Match Accuracy** (or field-level **F1** across normalized strings/digits).

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["CORD-v2 Receipts<br/>(HF Dataset)"] --> B["CLAHE Preprocessing<br/>(Contrast Normalization)"]
    A --> C["Baseline: Raw Full-Image<br/>EasyOCR"]
    B --> D["Stage 1: Text Detection<br/>(CRAFT Polygon Boxes)"]
    D --> E["Stage 2: Text Recognition<br/>(CRNN + CTC Transcripts)"]
    E --> F["Stage 3: Key-Value Extraction<br/>(Reading-Order + Regex)"]
    C --> G["Eval: CER, WER,<br/>Total Exact-Match"]
    F --> G
    G --> H["Artifacts: 01_eda.png,<br/>02_eval.png, metrics.json"]
```

---

## 4. Inputs & Outputs

| Stage / Submodel | Input Format | Output Format | Primary Metric | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Raw EasyOCR Baseline** | RGB receipt image | Full-page transcript string | CER, WER | Unprocessed OCR baseline |
| **CLAHE Preprocessing** | RGB PIL image | Contrast-enhanced RGB array | Visual readability | Handles faded thermal ink |
| **Stage 1: Text Detection** | Enhanced receipt array | Polygon/horizontal box list | Region count | Isolates candidate text lines |
| **Stage 2: Text Recognition** | Enhanced receipt array | `[(bbox, text, conf)]` | CER, WER | Converts text regions to strings |
| **Stage 3: Key-Value Extractor** | Sorted OCR lines | Normalized numeric `total_price` | Exact-Match Accuracy | Extracts structured field |

### Key Design Choices
- **CLAHE Before OCR:** Thermal receipts frequently fade unevenly; adaptive contrast enhancement boosts faint digits without saturating white paper.
- **Digit Normalization for Exact-Match:** Stripping punctuation (`.` / `,`) avoids penalizing cosmetic locale differences (e.g., `15,000` vs. `15.000`).
- **Reading-Order Sorting:** Sorting boxes by vertical centroid handles slightly skewed scans before scanning the same or next line for numeric totals.

---

## 5. Complexity, Latency & Model Assumptions

- **Bottleneck:** CRAFT text detection dominates latency on CPU (~1–3 s/image); GPU accelerates EasyOCR roughly 10×.
- **Cascade Error Propagation:** Any missed digit during Stage 1/2 (e.g., `0` read as `O`) directly causes a Stage 3 exact-match failure.
- **Assumption:** Documents are upright (0° ± 15°); upside-down or 90° rotated receipts require an orientation classifier first.

---

## 6. Experimental Results & Diagnostic Visualizations

| Pipeline Stage / Method | CER (↓) | WER (↓) | Total-Price Exact Match (↑) |
| :--- | :---: | :---: | :---: |
| **Raw EasyOCR Baseline** | 0.2647 | 0.6731 | — |
| **CLAHE + EasyOCR Recognition** | **0.2206** | **0.5439** | — |
| **Reading-Order + Regex Extractor** | — | — | **20.69%** |

*(Evaluated on 30 receipts from the official CORD-v2 test split.)*

### Why Did X Happen?
- **Why CLAHE cut CER by 16.7% (0.2647 → 0.2206) and WER by 19.2% (0.6731 → 0.5439):** Thermal receipts frequently suffer from faded ink, uneven phone-flash shadows, and low paper contrast; tile-wise adaptive equalization sharpens character strokes before CRAFT text detection and CRNN recognition.
- **Why WER (0.5439) is more than double CER (0.2206):** A single misread digit (e.g., `0` → `O` or `,` → `.`) creates a small character edit distance yet marks the *entire* price or item word token wrong.
- **Why regex `total_price` Exact Match landed at 20.69%:** Rule-based matching is fragile to cascading OCR errors, reading-order drift on tilted receipts, and ambiguous keywords (`SUBTOTAL`, `CASH`, `CHANGE` near `TOTAL`) — directly motivating multimodal/OCR-free transformers like **LayoutLMv3** and **Donut**.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **`01_eda.png`** | Inspect receipt aspect ratios, word counts, entity frequency, and GT word polygons | Tall narrow aspect ratios reflect receipts; green quads verify coordinate alignment | Dense numeric layouts and varied receipt aspect ratios make reading-order parsing non-trivial |
| **`02_eval.png`** | Compare raw vs. preprocessed CER/WER and inspect detected OCR text polygons | Left bars show CLAHE reducing both CER and WER; right polygons highlight EasyOCR detections | Preprocessing yields a large OCR gain, while structured extraction benefits strongly from layout-aware models |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** CLAHE `clipLimit` (`2.0`), EasyOCR `text_threshold` / `link_threshold`, reading-order line tolerance, regex keyword patterns.
- **False-Positive vs. False-Negative Cost:** In automated expense reimbursement, extracting the wrong total (**silent FP**) corrupts accounting totals — production systems gate low-confidence extractions for human-in-the-loop review.
- **Deployment Notes:** Pair lightweight ONNX DBNet/CRNN (`PaddleOCR`) for fast CPU microservices, or deploy **Donut / LayoutLMv3** quantized on GPU for complex multi-layout invoices.
- **Failure Modes:** Heavy paper creases breaking words, blurry low-light smartphone shots, handwritten tips, multi-currency formatting ambiguity.
- **Next Steps:** Add **deskewing / perspective rectification**, compare against **PaddleOCR**, or fine-tune **Donut** (`naver-clova-ix/donut-base-finetuned-cord-v2`) for end-to-end JSON generation.

---

## 8. Interview / Viva Q&A

**Q1. Why is CER usually much lower than WER on receipt OCR?**
A single character error (e.g., `15000` → `1S000`) counts as 1/5 = 0.20 in CER, but renders the entire word wrong (1/1 = 1.00) in WER.

**Q2. What is cascading error in modular OCR pipelines?**
Because extraction depends on recognition, which depends on detection, an error in an early stage (e.g., cropping off the last zero) permanently corrupts downstream field extraction even if the extractor logic is perfect.

**Q3. Why is digit normalization important when evaluating `total_price` on CORD-v2?**
Receipts use inconsistent thousands/decimal separators (`.` vs. `,`) and currency prefixes (`Rp`, `$`). Normalizing to digits tests semantic extraction accuracy rather than formatting punctuation.

### General Topic Interview Questions

**Q4. How does CTC loss train text recognizers without character-level bounding boxes?**
CTC introduces a special `blank` token and sums probabilities over all valid frame-to-character alignments that collapse (after removing repeats and blanks) to the target string, enabling end-to-end sequence training with only text labels.

**Q5. Compare LayoutLM vs. Donut for Document AI.**
LayoutLM is a *two-step* multimodal Transformer that takes OCR tokens + 2D bounding boxes + image features as input. Donut is an *OCR-free* end-to-end encoder–decoder that maps raw image pixels directly to structured JSON tokens, avoiding external OCR bottlenecks.

**Q6. Why are quad polygons better than axis-aligned boxes for scene/receipt text?**
Wrinkled paper and tilted camera angles rotate text lines; tight quad polygons isolate individual text strips without capturing distracting characters from adjacent lines.
**Q7. Why does CRAFT detect individual characters + affinity instead of full word boxes?**
Word-level detectors struggle on curved, tilted, or arbitrarily long lines. CRAFT predicts pixel-level character **region** scores and between-character **affinity** scores, linking characters smoothly into arbitrary polygons regardless of text curvature.

**Q8. When should you prefer CER vs. WER for evaluating OCR?**
Use **CER** for dense codes, totals, receipts, or handwritten IDs where a single wrong character alters meaning. Use **WER** for prose documents (contracts, invoices) where word-level readability and downstream NLP correctness matter most.

---

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr><th>Concept</th><th>Variant / Subtype</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong>Text Detection</strong></td>
      <td>CRAFT</td>
      <td>Character-level region and affinity heatmaps; handles curved and tilted text (EasyOCR).</td>
    </tr>
    <tr>
      <td>DBNet</td>
      <td>Differentiable binarization segmentation yielding fast, crisp text polygons.</td>
    </tr>
    <tr>
      <td>EAST</td>
      <td>Single-stage detector predicting rotated text rectangles directly.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Text Recognition</strong></td>
      <td>CRNN + CTC</td>
      <td>CNN + RNN trained with Connectionist Temporal Classification loss without char boxes.</td>
    </tr>
    <tr>
      <td>TrOCR</td>
      <td>Transformer image encoder paired with autoregressive text decoder for hard scans.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Information Extraction</strong></td>
      <td>Rule-Based / Regex</td>
      <td>Reading-order keyword search for totals and numeric values; fast and zero-shot.</td>
    </tr>
    <tr>
      <td>LayoutLM</td>
      <td>Multimodal Transformer fusing text, 2D box positions, and visual features for BIO tagging.</td>
    </tr>
    <tr>
      <td>Donut</td>
      <td>OCR-free end-to-end vision-to-JSON Transformer avoiding cascading OCR errors.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Evaluation Metrics</strong></td>
      <td>CER</td>
      <td>Character-level Levenshtein edit distance normalized by reference length.</td>
    </tr>
    <tr>
      <td>WER</td>
      <td>Word-level Levenshtein edit distance normalized by reference word count.</td>
    </tr>
    <tr>
      <td>Exact-Match / Field F1</td>
      <td>Checks exact agreement between extracted normalized field values and JSON ground truth.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

```bash
# Local Jupyter
cd 06-OCR-and-Document-AI
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

- **Zero-Auth Download:** Streams `naver-clova-ix/cord-v2` directly via Hugging Face `datasets`.
- **Expected Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`.
