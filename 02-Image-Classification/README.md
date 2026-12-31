# 02 — Satellite Land-Use & Land-Cover Classification

Deep learning models classify Sentinel-2 satellite tiles into 10 real-world land-use and land-cover categories.
This module uses **EuroSAT (RGB)** (27,000 images, 64 × 64 px, 10 balanced classes) loaded directly via `torchvision.datasets.EuroSAT`.
Headline benchmark results: **EfficientNet-B0** achieves **97.74% Test Accuracy / 0.9772 Macro F1** (+30.05% over SimpleCNN baseline), ahead of **ResNet-18** (97.43%) and **ViT-Tiny** (96.91%).

---

## 1. Dataset Card

| Attribute | Detail |
| :--- | :--- |
| **Dataset** | EuroSAT (RGB) — Sentinel-2 Satellite Imagery |
| **Source** | `torchvision.datasets.EuroSAT` / Hugging Face (zero-auth download, ~90 MB) |
| **Scale & Splits** | 27,000 images total — stratified split: 18,900 Train (70%) / 4,050 Val (15%) / 4,050 Test (15%) |
| **Image Specs** | 64 × 64 px, 3-channel RGB (`.jpg`), upsampled to 224 × 224 px for pretrained backbones |
| **Annotations** | Single-label multi-class targets (10 classes: `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`) |
| **Key Visual Challenges** | Visually similar vegetation classes (`AnnualCrop` vs. `PermanentCrop` vs. `Pasture`); narrow linear structures (`Highway`, `River`); low native spatial resolution (10 m/pixel); seasonal illumination variance |

---

## 2. Theoretical Foundations

### 2.0 Overview

Image classification learns a mapping $f_\theta : \mathbb{R}^{H \times W \times 3} \rightarrow \Delta^{C-1}$ assigning probability scores over $C$ classes using **cross-entropy loss**:

$$\mathcal{L}_{\text{CE}} = -\sum_{c=1}^{C} y_c \log \hat{p}_c, \qquad \hat{p}_c = \frac{e^{z_c}}{\sum_j e^{z_j}}$$

Modern vision pipelines leverage **transfer learning**: initializing a backbone pretrained on ImageNet-1K gives general edge, texture, and shape detectors. We can either **freeze the backbone** (feature extraction — fast, low overfitting risk on tiny datasets) or **fine-tune end-to-end** with a smaller learning rate so representations adapt to aerial top-down textures.

### 2.1 Baseline: Simple 3-Block CNN

A lightweight scratch CNN stacks `Conv2d → BatchNorm → ReLU → MaxPool` blocks ending in global average pooling and a linear head.
- **Advantages:** Few parameters, fast training, establishes a lower-bound sanity check.
- **Disadvantages:** Lacks deep semantic hierarchy and pretrained visual priors.
- **When to use:** Quick baseline debugging and verifying data pipelines before scaling up.

### 2.2 ResNet-18 (Residual Skip Connections)

Deep plain networks suffer from **vanishing gradients** and degradation. ResNet introduces identity **skip connections**:

$$\mathbf{y} = \mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{x}$$

Because gradients flow directly through the identity path ($\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = 1 + \frac{\partial \mathcal{F}}{\partial \mathbf{x}}$), networks train stably even at dozens or hundreds of layers.
- **Advantages:** Rock-solid inductive bias, fast convergence, easy to fine-tune and interpret (e.g., Grad-CAM).
- **Disadvantages:** Slightly higher parameter count than modern mobile CNNs for the same accuracy.
- **When to use:** Default workhorse CNN baseline for almost any classification task.

### 2.3 EfficientNet-B0 (Compound Scaling & MBConv)

EfficientNet balances **depth** ($d$), **width** ($w$), and **input resolution** ($r$) simultaneously via a compound coefficient $\phi$:

$$d = \alpha^\phi,\quad w = \beta^\phi,\quad r = \gamma^\phi \qquad \text{s.t. } \alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$$

Its building block is **MBConv** (Mobile Inverted Bottleneck Convolution): expand channels with $1 \times 1$ conv, apply lightweight **depthwise separable convolution**, reweight channels with **Squeeze-and-Excitation (SE)** attention, and project back with a linear $1 \times 1$ bottleneck.
- **Advantages:** Best accuracy-per-FLOP / accuracy-per-parameter ratio among CNNs.
- **Disadvantages:** Depthwise convolutions can be slightly slower per FLOP on older GPUs than dense $3 \times 3$ convs.
- **When to use:** Memory- or compute-constrained deployment and strong transfer learning with small checkpoints.

### 2.4 Vision Transformer — ViT-Tiny (Patch Embeddings & Self-Attention)

ViT treats an image as a sequence of non-overlapping $P \times P$ patches (e.g., $16 \times 16$, giving $N = (224/16)^2 = 196$ tokens), linearly projects each patch to dimension $D$, prepends a `[CLS]` token, adds positional embeddings, and applies Transformer encoder blocks with **Multi-Head Self-Attention (MHSA)**:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

- **Advantages:** Captures **global long-range context** from the very first layer (e.g., linking distant roads, riverbeds, and residential layouts).
- **Disadvantages:** Weak local inductive bias — requires large-scale pretraining (ImageNet/JFT) and careful regularization (`AdamW`, lower `lr`, cosine decay) to avoid overfitting.
- **When to use:** Tasks where global spatial layout matters and pretrained weights are available.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["EuroSAT RGB<br/>(27,000 × 64×64)"] --> B["Stratified Split<br/>(70 / 15 / 15)"]
    B --> C["Resize 224×224 + Augment<br/>(Flips, Rot, ColorJitter)"]
    C --> D["SimpleCNN Baseline"]
    C --> E["ResNet-18<br/>(Transfer Learning)"]
    C --> F["EfficientNet-B0<br/>(MBConv + SE)"]
    C --> G["ViT-Tiny<br/>(Patch16 Attention)"]
    D --> H["Eval: Accuracy, Macro F1,<br/>Confusion Matrix"]
    E --> H
    F --> H
    G --> H
    H --> I["Outputs: 01_eda.png, 02_eval.png,<br/>metrics.json, best .pt"]
```

---

## 4. Inputs & Outputs

| Model | Input Tensor | Output Tensor | Parameters (Approx.) | Role |
| :--- | :--- | :--- | :---: | :--- |
| **SimpleCNN** | `(B, 3, 224, 224)` | `(B, 10)` logits | ~0.1 M | Scratch baseline |
| **ResNet-18** | `(B, 3, 224, 224)` | `(B, 10)` logits | ~11.2 M | Classic residual CNN |
| **EfficientNet-B0** | `(B, 3, 224, 224)` | `(B, 10)` logits | ~4.0 M | Compound-scaled CNN |
| **ViT-Tiny (`patch16_224`)** | `(B, 3, 224, 224)` | `(B, 10)` logits | ~5.5 M | Global self-attention transformer |

### Key Design Choices
- **Vertical & Horizontal Flips + Rotation:** Unlike street photos (where sky is always up), satellite imagery is **rotation-invariant**, making vertical flips and 15° rotations physically valid augmentations.
- **ImageNet Normalization:** Matches pretrained backbone statistics for faster convergence in the first epoch.
- **AdamW + CosineAnnealingLR:** Decoupled weight decay and smooth cosine decay stabilize ViT fine-tuning while remaining effective for CNNs.
- **Macro F1 alongside Accuracy:** Ensures strong performance on every land-use class rather than masking confusion between similar crop categories.

---

## 5. Complexity, Latency & Model Assumptions

- **Convolutions vs. Self-Attention:** CNN layers scale linearly with spatial pixels $O(N \cdot k^2 C^2)$ with strong translation-equivariant local bias. Self-attention scales quadratically with token count $O(N^2 D)$ ($N = 196$ for 224×224, patch 16), making higher input resolutions noticeably costlier in VRAM.
- **Upsampling Trade-Off:** Native EuroSAT tiles are 64×64; upsampling to 224×224 enables ImageNet pretrained backbones (especially ViT-Tiny) at the cost of extra compute and memory per batch.
- **Assumptions:** Each tile is dominated by a single land-use class (single-label assumption; mixed boundary tiles may introduce label ambiguity).

---

## 6. Experimental Results & Diagnostic Visualizations

| Model | Test Accuracy | Test Macro F1 | Best Epoch Val Acc |
| :--- | :---: | :---: | :---: |
| **SimpleCNN (Baseline)** | 67.69% | 0.6592 | 67.07% |
| **ResNet-18** | 97.43% | 0.9738 | 97.30% |
| **EfficientNet-B0** | **97.74%** | **0.9772** | **97.52%** |
| **ViT-Tiny** | 96.91% | 0.9687 | 96.94% |

*(Trained for 3 epochs on a stratified 4,000-image train subset on GTX 1650 4 GB VRAM; evaluated on the full EuroSAT test split.)*

### Why Did X Happen?
- **Why pretrained models jumped +29–30% over SimpleCNN (67.69% → 97.74%):** With only 3 epochs on 4,000 training images, ImageNet-pretrained backbones start with rich edge, texture, and shape detectors that adapt immediately to aerial land-cover textures, whereas the 3-block scratch CNN must learn visual primitives from zero.
- **Why EfficientNet-B0 slightly beat ResNet-18 (97.74% vs. 97.43%) with fewer parameters:** Compound scaling and Squeeze-and-Excitation (SE) channel attention let MBConv blocks selectively emphasize discriminative color/texture channels (e.g., green vegetation vs. gray asphalt vs. blue water) cleanly in just ~15.6 MB of weights.
- **Why ViT-Tiny had the lowest train loss (0.0625) yet trailed EfficientNet-B0 slightly on test (96.91%):** Patch-16 self-attention lacks local convolutional inductive bias, so with only 4,000 training samples it memorizes training patches faster while generalizing slightly below the strongest CNNs — more data or epochs typically closes that gap.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **`01_eda.png`** | Check class balance, RGB channel intensity profiles, and native aspect ratios | Left confirms balanced 10 classes in the train split; KDE shows R/G/B separation across vegetation vs. water | All tiles are 64×64 square RGB images with clear chromatic cues across land-use classes |
| **`02_eval.png`** | Compare test Accuracy/Macro F1 across architectures and pinpoint class confusions | Left bar chart ranks models; right confusion matrix highlights off-diagonal errors for `EfficientNet-B0` | All three pretrained architectures exceed 96.8% Macro F1; remaining errors cluster around visually similar vegetation/crop classes |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `IMG_SIZE` (`64` vs. `224`), `BATCH_SIZE` (`32`/`64`), `EPOCHS` (`2–3` quick run, `15–20` full convergence), learning rate (`3e-4` for CNNs, `1e-4` for ViT-Tiny).
- **False-Positive vs. False-Negative Cost:** Misclassifying `Industrial` or `Residential` zones as `Forest` distorts urban monitoring maps; class-specific recall should be checked for policy-critical land cover classes.
- **Deployment Notes:** Export best checkpoint to **ONNX** / **TensorRT** with **FP16 or INT8 quantization** for batch tile inference over large GeoTIFF rasters. EfficientNet-B0 (<20 MB) is ideal for edge/serverless deployment.
- **Failure Modes:** Cloud cover, seasonal snow/drought shifts, RGB-only limitation (missing Sentinel-2 NIR/SWIR spectral bands that strongly separate vegetation from soil).
- **Next Steps:** Switch to EuroSAT **13-band multispectral** data, add **Grad-CAM / Attention Rollout** explainability maps, and try test-time augmentation (TTA) or label smoothing.

---

## 8. Interview / Viva Q&A

**Q1. Why did we use a smaller learning rate for ViT-Tiny (`1e-4`) than SimpleCNN (`1e-3`)?**
Pretrained ViT weights sit in a sensitive flat basin and self-attention layers lack strong local inductive bias; large gradient updates rapidly distort pretrained patch/attention representations (catastrophic forgetting).

**Q2. When should you freeze the backbone vs. fine-tune end-to-end?**
Freeze the backbone when the dataset is very small (<1k images) and similar to ImageNet to avoid overfitting. Fine-tune end-to-end (often with differential learning rates) when you have enough data or a domain shift like top-down satellite imagery.

**Q3. Why is Macro F1 informative even on a balanced dataset like EuroSAT?**
While EuroSAT is nearly balanced, a single hard class pair (e.g., `PermanentCrop` vs. `HerbaceousVegetation`) can lower per-class precision/recall unevenly; Macro F1 weights every class equally so weak classes cannot hide behind strong ones.

### General Topic Interview Questions

**Q4. How do ResNet skip connections solve the vanishing gradient problem?**
They create an additive identity shortcut so gradients propagate backward unchanged through the sum term (`+1`), preventing repeated multiplication by small weights from driving early-layer gradients to zero.

**Q5. What is the key idea behind EfficientNet's compound scaling?**
Instead of scaling only depth, width, or resolution arbitrarily, compound scaling scales all three jointly with fixed ratios derived from a small grid search, balancing receptive field, feature capacity, and fine spatial detail under a FLOP budget.

**Q6. What is the role of the `[CLS]` token and positional embeddings in ViT?**
Because self-attention is permutation-equivariant, positional embeddings inject 2D patch location information. The learnable `[CLS]` token aggregates global context across all patches through self-attention layers and feeds the final linear classification head.
**Q7. What are the core trade-offs between CNNs and Vision Transformers (ViTs)?**
CNNs have strong local translation-equivariant inductive bias, making them data-efficient on small-to-medium datasets with linear spatial scaling. ViTs capture global patch interactions from layer 1, but lack local inductive bias (needing large-scale pretraining) and scale quadratically ($O(N^2)$) with patch count.

**Q8. How would you prevent overfitting when transfer learning on just 1,000 images?**
Use a pretrained backbone, replace the classification head, freeze early layers first to train only the head, then selectively unfreeze deeper blocks with a very low learning rate (`1e-4`–`1e-5`), weight decay, and strong augmentations (random flips, crops, color jitter).

---

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr><th>Concept</th><th>Variant / Subtype</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><strong>Transfer Learning</strong></td>
      <td>Frozen Backbone</td>
      <td>Uses pretrained weights as a fixed feature extractor; trains only the new classification head.</td>
    </tr>
    <tr>
      <td>End-to-End Fine-Tuning</td>
      <td>Unfreezes backbone layers with a lower learning rate to adapt features to the target domain.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>CNN Architectures</strong></td>
      <td>ResNet-18</td>
      <td>Uses additive identity skip connections to stabilize gradient flow in deep networks.</td>
    </tr>
    <tr>
      <td>EfficientNet-B0</td>
      <td>Compound scales depth, width, and resolution using MBConv + Squeeze-and-Excitation blocks.</td>
    </tr>
    <tr>
      <td>Depthwise Separable Conv</td>
      <td>Factorizes standard conv into per-channel spatial filtering + 1&times;1 pointwise mixing to cut FLOPs.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Vision Transformer</strong></td>
      <td>Patch Embedding</td>
      <td>Splits an image into P&times;P patches and projects each flattened patch into a token vector.</td>
    </tr>
    <tr>
      <td>Positional Embedding</td>
      <td>Adds spatial coordinate information because self-attention is otherwise permutation-invariant.</td>
    </tr>
    <tr>
      <td>Multi-Head Self-Attention</td>
      <td>Computes pairwise token affinities across multiple heads to model global image context.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Training Regularization</strong></td>
      <td>AdamW</td>
      <td>Adaptive optimizer with decoupled weight decay, standard for Vision Transformers.</td>
    </tr>
    <tr>
      <td>Cosine Annealing LR</td>
      <td>Smoothly decays the learning rate along a cosine curve toward zero for stable convergence.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Evaluation Metrics</strong></td>
      <td>Top-1 Accuracy</td>
      <td>Fraction of samples whose highest-scoring predicted class matches the ground truth.</td>
    </tr>
    <tr>
      <td>Macro F1</td>
      <td>Unweighted mean of per-class F1 scores, ensuring balanced sensitivity across all classes.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

```bash
# Local Jupyter
cd 02-Image-Classification
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

- **Zero-Auth Download:** `torchvision.datasets.EuroSAT` downloads automatically to `data/raw/`.
- **Expected Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and lightweight best checkpoint in `models/` (saved only if `< 50 MB`).
