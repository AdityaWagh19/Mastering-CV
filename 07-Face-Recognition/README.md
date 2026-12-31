# 07 — In-the-Wild Face Verification & Embedding Matching

An end-to-end biometric verification pipeline performs **face detection & alignment → deep embedding extraction → cosine-similarity matching**.
This module uses **LFW (Labeled Faces in the Wild)** official identity-disjoint verification pairs via `sklearn.datasets.fetch_lfw_pairs`.
Headline benchmark results (1,000 identity-disjoint LFW test pairs): **MTCNN + InceptionResnetV1 (VGGFace2)** achieves **98.20% Accuracy / 0.9966 ROC-AUC / 1.80% EER / 97.20% TAR@FAR=1%**, crushing the raw pixel baseline (63.10% Acc / 8.80% TAR@FAR=1%).

---

## 1. Dataset Card

| Attribute | Detail |
| :--- | :--- |
| **Dataset** | LFW (Labeled Faces in the Wild — Funneled Color Pairs) |
| **Source** | `sklearn.datasets.fetch_lfw_pairs` (official benchmark, zero-auth download, ~180 MB) |
| **Scale & Splits** | Official **identity-disjoint** splits: 2,200 Train (calibration) pairs / 1,000 Test pairs (configurable cap on CPU) |
| **Image Specs** | Aligned RGB celebrity portraits (funneled crops, float32 `[0, 1]`) |
| **Annotations** | Binary same-identity verification labels (`1 = Same`, `0 = Different`) |
| **Key Visual Challenges** | Unconstrained pose, harsh lighting, occlusion (sunglasses/hats), facial expressions, aging across photos of the same identity |

---

## 2. Theoretical Foundations

### 2.0 Overview

Face recognition splits into two distinct tasks:
- **Verification (1:1):** *"Are these two images the same person?"* — compares pair similarity against a calibrated threshold $\tau$.
- **Identification (1:N):** *"Who is this person among $N$ enrolled identities?"* — retrieves the nearest gallery embedding via cosine or Euclidean search.

### 2.1 Baseline: Raw Flattened-Pixel Cosine Similarity

Flattens both RGB images into 1D vectors, L2-normalizes them, and computes cosine similarity.
- **Advantages:** Instant sanity check, zero pretrained weights.
- **Disadvantages:** Completely brittle to lighting, pose, background, and expression shifts.

### 2.2 Stage 1: Face Detection & Alignment (Haar vs. MTCNN vs. RetinaFace)

- **Haar Cascades (Classical):** Fast integral-image Viola-Jones detector; struggles on profile angles and harsh shadows.
- **MTCNN (Multi-task Cascaded CNN — Notebook):** Three-stage cascade (`P-Net → R-Net → O-Net`) predicting bounding boxes and **5 facial landmarks** (eyes, nose, mouth corners) for consistent alignment crops (`160 × 160`).
- **RetinaFace (Modern):** Single-stage dense anchor detector with multi-task landmark regression; state-of-the-art recall on crowded/tiny faces.

### 2.3 Stage 2: Deep Metric Learning Embeddings (FaceNet & ArcFace)

- **FaceNet (`InceptionResnetV1` pretrained on VGGFace2 — Notebook):** Maps aligned faces to compact **512-D L2-normalized vectors** on the unit hypersphere. Trained with **Triplet Loss**:

$$\mathcal{L}_{\text{triplet}} = \max\!\bigl(0,\; \|f(a) - f(p)\|_2^2 - \|f(a) - f(n)\|_2^2 + m\bigr)$$

pulling anchor–positive pairs closer than anchor–negative pairs by margin $m$.
- **ArcFace (Additive Angular Margin Loss — Syllabus Overview):** Adds an explicit angular margin $m$ directly inside softmax ($\cos(\theta_{y_i} + m)$) on the hypersphere, yielding even tighter intra-class clusters and stronger open-set separation.

### 2.4 Stage 3: Similarity Matching & Biometric Evaluation

For L2-normalized embeddings $\hat{\mathbf{u}}, \hat{\mathbf{v}}$:

$$\cos(\theta) = \hat{\mathbf{u}} \cdot \hat{\mathbf{v}}, \qquad \|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|_2^2 = 2 - 2\cos(\theta)$$

So cosine similarity and squared Euclidean distance induce the **exact same ranking**.
- **FAR (False Acceptance Rate):** Fraction of *impostor* (different-person) pairs wrongly accepted ($\text{score} \ge \tau$).
- **FRR (False Rejection Rate):** Fraction of *genuine* (same-person) pairs wrongly rejected ($\text{score} < \tau$).
- **EER (Equal Error Rate):** Operating point where $\text{FAR} = \text{FRR}$ (lower is better).
- **ROC-AUC & TAR@FAR=1%:** Area under the ROC curve and True Acceptance Rate at strict 1% false acceptance.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["LFW Identity-Disjoint<br/>Verification Pairs"] --> B["Baseline: Raw Pixel<br/>Cosine Similarity"]
    A --> C["Stage 1: MTCNN<br/>Detection & Alignment"]
    C --> D["Stage 2: InceptionResnetV1<br/>(512-D VGGFace2 Embeddings)"]
    D --> E["Stage 3: L2-Norm<br/>Cosine Matching"]
    B --> F["Eval: ROC-AUC, EER,<br/>Accuracy, TAR@FAR=1%"]
    E --> F
    F --> G["Artifacts: 01_eda.png,<br/>02_eval.png, metrics.json"]
```

---

## 4. Inputs & Outputs

| Stage / Submodel | Input Shape | Output Shape | Primary Metric | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Raw Pixel Baseline** | Two RGB arrays | Cosine score scalar | ROC-AUC, EER, Acc | Lower-bound non-learned baseline |
| **MTCNN Aligner** | RGB PIL image | `(3, 160, 160)` tensor | Detection rate | Standardizes face pose/crop |
| **InceptionResnetV1 (VGGFace2)** | `(B, 3, 160, 160)` | `(B, 512)` L2-norm vector | Cosine separability | Deep identity embedding extractor |
| **Threshold Matcher** | Similarity scores + labels | Binary match `{0, 1}` | Accuracy, TAR@FAR=1% | Decision rule calibration |

### Key Design Choices
- **Identity-Disjoint Splits:** Official LFW `train` and `test` pairs guarantee no test identity appears during calibration — reflecting real-world open-set deployment.
- **Fallback Center Crop:** When MTCNN skips an already tightly cropped face, resizing to `160 × 160` prevents dropping test pairs silently.
- **Reporting TAR@FAR=1%:** Real security systems operate at low false-acceptance points, not just overall accuracy at EER.

---

## 5. Complexity, Latency & Model Assumptions

- **Parameter Footprint:** `MTCNN` (~0.5 M params) + `InceptionResnetV1` (~23.5 M params, 512-D output = 2 KB per enrolled face as float32).
- **Large-Scale Search:** For $N$ enrolled gallery identities, brute-force cosine search is $O(ND)$; production 1:N systems use **FAISS** (HNSW / IVF) for millisecond approximate nearest-neighbor lookup.
- **Bias & Fairness Note:** Pretrained face models can exhibit unequal FAR/FRR across demographics, age groups, and lighting conditions — always audit subgroup error rates before real-world use.

---

## 6. Experimental Results & Diagnostic Visualizations

| Method | ROC-AUC | Accuracy (@EER) | EER (↓) | TAR@FAR=1% (↑) | Optimal Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw Pixel Cosine Baseline** | 0.6876 | 63.10% | 0.3690 | 8.80% | 0.9287 |
| **MTCNN + InceptionResnetV1 (VGGFace2)** | **0.9966** | **98.20%** | **0.0180** | **97.20%** | 0.4156 |

### Why Did X Happen?
- **Why raw pixel similarity failed at low FAR (8.80% TAR@FAR=1%):** Raw pixel vectors treat illumination, background brightness, and slight pose shifts as huge differences — notice the raw cosine scores cluster near `0.93` for *both* genuine and impostor pairs, leaving almost no margin for strict security thresholds.
- **Why MTCNN + VGGFace2 FaceNet jumped to 0.9966 ROC-AUC / 1.80% EER:** Landmark-based alignment normalizes eye/nose/mouth geometry before extracting 512-D L2-normalized identity embeddings trained specifically for metric separability, pushing genuine pairs cleanly above `0.42` cosine similarity while keeping impostors near `0.0`.
- **Why `TAR@FAR=1%` (97.20%) matters more than raw Accuracy:** Real authentication systems must keep impostor acceptance below 1% rather than just optimizing balanced EER accuracy.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **`01_eda.png`** | Check pair label balance, brightness, and contrast distributions | Confirms 50/50 matched vs. mismatched pairs and wide lighting variation | Balanced evaluation pairs with realistic brightness/contrast spread |
| **`02_eval.png`** | Visualize ROC curve improvement and cosine-similarity separation between classes | Left ROC curve hugs the top-left corner; right KDE cleanly separates green (Same) from orange (Different) | VGGFace2 embeddings achieve near-perfect separation with only 1.8% EER |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `image_size=160`, `margin=14` (MTCNN padding), similarity decision threshold $\tau$ (calibrated on `dev` split).
- **False-Positive vs. False-Negative Cost:**
  - *High-security access control (unlock/banking):* Minimize **FAR** (strict high $\tau$) even at slightly higher FRR (user retries).
  - *Watchlist / investigative search:* Favor higher **Recall / TAR** (moderate $\tau$) with human verification.
- **Deployment Notes:** Export embeddings extractor to **ONNX / TensorRT**, store only encrypted embeddings (not raw photos), and add **liveness / anti-spoofing** (blink/depth/texture checks) against printed-photo or screen replay attacks.
- **Failure Modes:** Extreme profile angles, masks/sunglasses covering landmarks, identical twins, severe low-light blur.
- **Next Steps:** Benchmark **ArcFace (`InsightFace`)** vs. FaceNet, add **FAISS 1:N identification**, and evaluate subgroup fairness metrics.

---

## 8. Interview / Viva Q&A

**Q1. What is the difference between face verification and face identification?**
Verification is **1:1** matching (checking if two faces belong to the same claimed identity). Identification is **1:N** search (matching a query face against a gallery database of $N$ identities).

**Q2. Why are cosine similarity and Euclidean distance equivalent for L2-normalized embeddings?**
Because $\|\hat{\mathbf{u}}\|_2 = \|\hat{\mathbf{v}}\|_2 = 1$, expanding $\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|_2^2$ gives $2 - 2(\hat{\mathbf{u}} \cdot \hat{\mathbf{v}}) = 2 - 2\cos(\theta)$, which is strictly monotonic in cosine similarity.

**Q3. Why must face recognition benchmarks be identity-disjoint?**
If the same person appears in both train and test, a model can memorize identity-specific artifacts (haircut, studio lighting) instead of learning generalizable facial geometry for unseen people (*open-set* generalization).

### General Topic Interview Questions

**Q4. Compare Triplet Loss (FaceNet) vs. ArcFace margin loss.**
Triplet loss optimizes relative pairwise distances across `(anchor, positive, negative)` triples, which requires careful hard-negative mining. ArcFace adds an explicit angular margin $m$ directly to the target class angle inside softmax on the unit hypersphere — simpler to train and produces tighter angular clusters.

**Q5. What is EER (Equal Error Rate)?**
EER is the point on the ROC/DET curve where the False Acceptance Rate equals the False Rejection Rate ($\text{FAR} = \text{FRR}$). Lower EER indicates better overall biometric discrimination.

**Q6. Why is face alignment important before embedding extraction?**
Deep face embedders assume consistent locations for eyes, nose, and mouth. Aligning via facial landmarks removes in-plane rotation and scale jitter so the network dedicates its capacity to identity rather than pose normalization.
**Q7. Why did ArcFace outperform standard Softmax and CosFace in deep face recognition?**
ArcFace adds an explicit angular margin $m$ directly to the angle $\theta$ between the normalized feature vector and class weight vector inside hyperspherical softmax ($\cos(\theta + m)$). This enforces tighter intra-class angular clusters and cleaner open-set separation across unseen identities.

**Q8. How do you choose a similarity threshold $\tau$ using FAR and FRR?**
Raising $\tau$ makes authentication stricter (lowers **FAR**, fewer impostors accepted) at the cost of higher **FRR** (more legitimate users asked to retry). Tune $\tau$ on a held-out identity-disjoint validation set to match business risk — e.g., banking targets very low FAR, while consumer tagging balances near EER.

---

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr><th>Concept</th><th>Variant / Subtype</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><strong>Recognition Tasks</strong></td>
      <td>Verification (1:1)</td>
      <td>Compares two faces against a threshold to confirm a claimed identity.</td>
    </tr>
    <tr>
      <td>Identification (1:N)</td>
      <td>Searches a gallery database to find the closest matching identity.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Face Detectors</strong></td>
      <td>Haar Cascades</td>
      <td>Classical integral-image detector; fast on frontal faces, weak on pose/shadows.</td>
    </tr>
    <tr>
      <td>MTCNN</td>
      <td>Three-stage CNN cascade yielding bounding boxes and 5 alignment landmarks.</td>
    </tr>
    <tr>
      <td>RetinaFace</td>
      <td>Modern single-stage dense detector with accurate landmark regression in crowds.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Embedding Losses</strong></td>
      <td>Triplet Loss (FaceNet)</td>
      <td>Pulls same-identity pairs closer than impostors by Euclidean margin m.</td>
    </tr>
    <tr>
      <td>ArcFace Loss</td>
      <td>Adds angular margin m inside hyperspherical softmax for tight open-set clusters.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Similarity Metrics</strong></td>
      <td>Cosine Similarity</td>
      <td>Dot product of L2-normalized vectors measuring directional agreement.</td>
    </tr>
    <tr>
      <td>Euclidean Distance</td>
      <td>Straight-line L2 distance; strictly equivalent ranking to cosine on unit sphere.</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>Biometric Metrics</strong></td>
      <td>FAR</td>
      <td>False Acceptance Rate &mdash; impostor pairs wrongly accepted above threshold.</td>
    </tr>
    <tr>
      <td>FRR</td>
      <td>False Rejection Rate &mdash; genuine pairs wrongly rejected below threshold.</td>
    </tr>
    <tr>
      <td>EER</td>
      <td>Equal Error Rate where FAR equals FRR (lower is better).</td>
    </tr>
    <tr>
      <td>TAR@FAR=1%</td>
      <td>True Acceptance Rate operating at a strict 1% false-acceptance ceiling.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

```bash
# Local Jupyter
cd 07-Face-Recognition
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

- **Zero-Auth Download:** Downloads LFW verification pairs automatically via `sklearn.datasets.fetch_lfw_pairs`.
- **Expected Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`.
