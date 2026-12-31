# 01 — Industrial Steel Surface Defect Inspection Pipeline

Classical computer vision detects and localizes surface defects on hot-rolled steel strips without requiring GPU training.
This module uses **NEU-DET** (1,800 grayscale images, 200 × 200 px, 6 industrial defect classes) with Pascal VOC XML bounding boxes.
Headline benchmark results: **Canny + Morphology Contours** achieves **IoU 0.4428 / F1 0.5639 / Recall 0.7700** (+0.1578 IoU over Otsu baseline); **Bilateral** achieves **31.19 dB PSNR** (SSIM 0.7521) on Gaussian noise denoising.

---

## 1. Dataset Card

| Attribute | Detail |
| :--- | :--- |
| **Dataset** | NEU Surface Defect Database (`NEU-DET`) |
| **Source** | Kaggle (`kaustubhdikshit/neu-surface-defect-database`) / Northeastern University |
| **Scale & Splits** | 1,800 images total — stratified split: 1,260 Train (70%) / 270 Val (15%) / 270 Test (15%) |
| **Image Specs** | 200 × 200 px, single-channel grayscale (`.jpg` / `.bmp`), 8-bit intensity `[0, 255]` |
| **Annotations** | Image-level class label (6 classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`) + Pascal VOC XML bounding boxes (`xmin, ymin, xmax, ymax`) |
| **Key Visual Challenges** | Low local contrast between defect and steel background; uneven illumination across strips; intra-class texture variability (e.g., fine crazing cracks vs. broad patches); specular glare and surface noise |

---

## 2. Theoretical Foundations

### 2.0 Overview

Classical image processing treats an image as a discrete 2D intensity function $I(x, y) \in [0, 255]$ and extracts structure through deterministic spatial and frequency operations. A standard inspection pipeline flows through **contrast enhancement**, **denoising**, **edge/gradient extraction**, **morphological cleanup**, and **geometric/contour localization**. Unlike learned CNNs, every stage is transparent, fast on CPU, and interpretable via pixel-level mathematics.

#### Color Spaces & Intensity Representation
- **BGR / RGB:** OpenCV loads color images in BGR channel order by default, whereas Matplotlib and PIL expect RGB.
- **HSV (Hue, Saturation, Value):** Separates chromaticity ($H, S$) from brightness ($V$), making thresholding robust to lighting changes.
- **CIE Lab ($L^*a^*b^*$):** Perceptually uniform color space separating lightness ($L^*$) from green–red ($a^*$) and blue–yellow ($b^*$) opponent channels; ideal for industrial color-shift checks and applying CLAHE only to luminance.
- **Grayscale:** Collapses color to a single luminance channel; for NEU-DET, steel strip images are natively grayscale, removing redundant channels.

#### Histogram Equalization & CLAHE
Global Histogram Equalization stretches the cumulative distribution function (CDF) of pixel intensities to span $[0, 255]$, which can amplify background noise on flat regions. **CLAHE (Contrast Limited Adaptive Histogram Equalization)** divides the image into non-overlapping tiles (e.g., $8 \times 8$), clips each histogram bin at threshold $\beta$ (`clipLimit`), redistributes excess counts uniformly, and applies bilinear interpolation across tile boundaries.
- **Advantages:** Enhances faint micro-cracks and low-contrast pits without blowing out bright regions.
- **Disadvantages:** Over-aggressive `clipLimit` amplifies sensor grain.
- **When to use:** Unevenly lit medical, industrial, or aerial imagery prior to edge detection or thresholding.

### 2.1 Convolution & Smoothing Filters (Gaussian vs. Median vs. Bilateral)

Linear spatial filtering replaces each pixel with a weighted sum over a neighborhood kernel $K$ of size $(2k+1) \times (2k+1)$:

$$I'(x, y) = \sum_{i=-k}^{k} \sum_{j=-k}^{k} K(i, j)\, I(x - i, y - j)$$

- **Gaussian Blur:** Uses an isotropic bell-curve kernel $G_\sigma(i,j) = \frac{1}{2\pi\sigma^2}\exp\!\left(-\frac{i^2+j^2}{2\sigma^2}\right)$. Smooths high-frequency Gaussian noise effectively, but blurs sharp defect edges.
- **Median Filter:** Non-linear rank filter that outputs the median intensity in the window. Eliminates salt-and-pepper impulse noise while preserving step edges better than Gaussian blur.
- **Bilateral Filter:** Combines a spatial Gaussian $G_{\sigma_s}$ with an intensity-range Gaussian $G_{\sigma_r}$:

$$I'(p) = \frac{1}{W_p} \sum_{q \in \Omega} G_{\sigma_s}(\|p - q\|)\, G_{\sigma_r}(|I(p) - I(q)|)\, I(q)$$

| Method | Strengths | Limitations | Best Use Case |
| :--- | :--- | :--- | :--- |
| **Gaussian** | Fast ($O(k)$ separable), smooths additive noise | Blurs edges and thin scratches | Pre-smoothing before Sobel/Canny |
| **Median** | Removes impulse/speckle noise, preserves steps | Slightly slower sorting; can round thin corners | Hot-pixel or dust-artifact removal |
| **Bilateral** | Denoises flat regions while keeping edges razor-sharp | Slower ($O(k^2)$ per pixel, non-separable) | Industrial steel defect pre-processing |

### 2.2 Otsu Thresholding (Baseline)

Otsu's method automatically selects a global threshold $t^*$ that maximizes inter-class variance between foreground and background pixels:

$$\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,\bigl(\mu_0(t) - \mu_1(t)\bigr)^2$$

- **Advantages:** Parameter-free, instantaneous, reproducible baseline.
- **Disadvantages:** Assumes a bimodal intensity histogram; struggles under gradients or uneven lighting.
- **When to use:** Quick baseline segmentation on controlled, uniformly illuminated parts.

### 2.3 Edge Detectors (Sobel vs. Laplacian vs. Canny)

- **Sobel Operator:** Approximates first-order spatial derivatives $G_x, G_y$ using $3 \times 3$ separable kernels with built-in smoothing. Gradient magnitude is $M = \sqrt{G_x^2 + G_y^2}$ and orientation is $\theta = \operatorname{atan2}(G_y, G_x)$.
- **Laplacian Operator:** Computes the isotropic second-order derivative $\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$. Sensitive to fine details and zero-crossings, but amplifies noise strongly unless preceded by Gaussian smoothing (**LoG — Laplacian of Gaussian**).
- **Canny Edge Detector:** Multi-stage optimal edge detector:
  1. Gaussian smoothing to suppress noise.
  2. Sobel gradient magnitude $M$ and quantized direction $\theta$.
  3. **Non-Maximum Suppression (NMS)** along the gradient direction to thin edges to 1 pixel.
  4. **Double-Threshold Hysteresis** (`threshold1` low, `threshold2` high): strong pixels ($> T_{\text{high}}$) are kept; weak pixels ($T_{\text{low}} \le M \le T_{\text{high}}$) are kept only if connected to a strong edge.

- **When to use:** Sobel for fast gradient maps; LoG for blob/crack emphasis; Canny for clean, connected object boundaries.

### 2.4 Morphological Operations & Contour Localization

Given a binary mask $A$ and structuring element $B$:
- **Erosion** ($A \ominus B$) shrinks bright regions, removing isolated speckle noise.
- **Dilation** ($A \oplus B$) expands bright regions, bridging tiny gaps in broken cracks.
- **Opening** ($A \circ B = (A \ominus B) \oplus B$) removes small noise specks without shrinking large defects.
- **Closing** ($A \bullet B = (A \oplus B) \ominus B$) fills small dark holes and connects fragmented edge segments.

`cv2.findContours` extracts connected boundaries from the closed edge map; filtering by `contourArea >= min_area` removes spurious noise and yields bounding boxes for localization evaluation against Pascal VOC XML boxes.

### 2.5 Related Classical Vision Syllabus Concepts

- **Hough Transform:** Maps collinear edge pixels in image space $(x, y)$ into parameter space $(\rho, \theta)$ via $\rho = x\cos\theta + y\sin\theta$ to detect straight scratches, lanes, or circles even with partial occlusion.
- **SIFT & ORB Feature Descriptors:** **SIFT** (Scale-Invariant Feature Transform) builds a Difference-of-Gaussians pyramid to find scale/rotation-invariant keypoints with 128-D gradient descriptors. **ORB** (Oriented FAST and Rotated BRIEF) pairs fast corner detection with binary descriptors matched via Hamming distance — much faster for real-time matching and stitching.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["NEU-DET Grayscale Images<br/>+ Pascal VOC XML"] --> B["CLAHE Contrast Enhancement<br/>(clip=2.0, grid=8×8)"]
    B --> C["Denoising Benchmark<br/>(Gaussian / Median / Bilateral)"]
    C --> D["Edge Extraction<br/>(Sobel / Laplacian / Canny)"]
    D --> E["Morphological Closing<br/>+ Contour Filtering"]
    B --> F["Baseline: Otsu Thresholding"]
    E --> G["Eval: PSNR, SSIM, IoU, F1"]
    F --> G
    G --> H["Artifacts: 01_eda.png,<br/>02_eval.png, metrics.json"]
```

---

## 4. Inputs & Outputs

| Stage / Submodel | Input Shape & Type | Output Shape & Type | Primary Metric | Role in Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **CLAHE Preprocessing** | `(H, W)` uint8 grayscale | `(200, 200)` uint8 grayscale | Visual contrast | Normalizes uneven illumination across steel strips |
| **Gaussian / Median / Bilateral** | `(200, 200)` noisy uint8 | `(200, 200)` denoised uint8 | PSNR (dB), SSIM | Measures noise suppression vs. edge preservation |
| **Otsu Baseline** | `(200, 200)` enhanced uint8 | `(200, 200)` binary `{0, 1}` | IoU, Precision, Recall, F1 | Fast parameter-free segmentation baseline |
| **Sobel / Laplacian / Canny** | `(200, 200)` bilateral uint8 | `(200, 200)` binary edge map | IoU, F1 (post-closing) | Compares 1st-order, 2nd-order, and hysteresis edges |
| **Canny + Morphology Contours** | `(200, 200)` uint8 grayscale | Binary mask + `[(x1,y1,x2,y2)]` | IoU, Precision, Recall, F1 | End-to-end classical defect box localization |

### Key Design Choices
- **Bilateral before Canny:** Unlike Gaussian blur, bilateral filtering suppresses grainy steel texture while keeping thin scratch edges sharp for hysteresis tracking.
- **Box-to-Mask Conversion for Evaluation:** Because NEU-DET provides rectangular XML boxes (not pixel masks), evaluating against filled box masks gives a consistent, apples-to-apples region metric across thresholding, edge, and contour pipelines.
- **Fixed Gaussian Noise ($\sigma = 15$) for Denoising Benchmark:** Injecting controlled noise lets us compute exact reference-based `PSNR` and `SSIM` against clean original images.

---

## 5. Complexity, Latency & Model Assumptions

| Operation | Time Complexity ($N = H \times W$ pixels, kernel $k$) | Memory Footprint | Key Assumption |
| :--- | :--- | :--- | :--- |
| **CLAHE** | $O(N)$ | Negligible (tile histograms) | Local illumination varies smoothly across tiles |
| **Gaussian Blur (separable)** | $O(N \cdot k)$ | $O(N)$ | Additive zero-mean isotropic noise |
| **Median / Bilateral** | $O(N \cdot k^2)$ (bilateral) | $O(N)$ | Defects differ from background by intensity jumps |
| **Sobel / Laplacian / Canny** | $O(N)$ | $O(N)$ | Defect boundaries exhibit strong intensity gradients |
| **Contour Extraction** | $O(N)$ | $O(\text{contours})$ | Defects form connected regions larger than `min_area` |

- **Latency Intuition:** Entire classical pipeline processes 200×200 images at hundreds of FPS on a single CPU core with zero GPU memory requirement.
- **Resolution Sensitivity:** Fixed pixel kernels (`5×5`, `9×9`) and `min_area=120` depend on image resolution; resizing to higher resolutions requires scaling kernel sizes proportionally.

---

## 6. Experimental Results & Diagnostic Visualizations

| Method | PSNR (dB) | SSIM | Test IoU | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Otsu Baseline** | — | — | 0.2850 | 0.4232 | 0.5523 | 0.4207 |
| **Gaussian Blur** | 31.1465 | **0.7630** | — | — | — | — |
| **Median Blur** | 29.9823 | 0.6805 | — | — | — | — |
| **Bilateral Filter** | **31.1885** | 0.7521 | — | — | — | — |
| **Sobel + Closing** | — | — | 0.3598 | **0.6304** | 0.5152 | 0.5100 |
| **Laplacian + Closing** | — | — | 0.3286 | 0.5180 | 0.6172 | 0.4610 |
| **Canny + Closing** | — | — | 0.2415 | 0.6175 | 0.3603 | 0.3508 |
| **Canny + Morphology Contours** | — | — | **0.4428** | 0.5631 | **0.7700** | **0.5639** |

### Why Did X Happen?
- **Why Bilateral won PSNR (31.19 dB) while Gaussian edged out SSIM (0.7630 vs. 0.7521):** The benchmark injected additive zero-mean Gaussian noise ($\sigma = 15$), which matches Gaussian blur's optimal linear smoothing assumption globally. Bilateral filtering achieved higher PSNR by avoiding edge smearing along sharp defect borders, whereas Median filtering trailed (29.98 dB PSNR, 0.6805 SSIM) because rank filtering is optimized for impulse (salt-and-pepper) noise rather than smooth Gaussian grain.
- **Why Canny + Closing alone scored lower recall (0.3603) than Sobel (0.5152):** Canny outputs crisp 1-pixel-wide boundary outlines. Applying a single `7×7` morphological close leaves large defect interiors hollow, which lowers overlap against filled rectangular ground-truth XML boxes.
- **Why Canny + Morphology Contours jumped to the top (IoU 0.4428, Recall 0.7700, F1 0.5639):** Filling external contour bounding boxes bridges hollow edge interiors into solid regions aligned with the ground-truth box format, more than doubling Canny's recall while keeping precision competitive (0.5631).
- **Why Otsu baseline struggled (IoU 0.2850, F1 0.4207):** Global thresholding assumes a bimodal intensity histogram; textured steel grain and uneven lighting across classes like `rolled-in_scale` and `crazing` produce widespread false-positive blobs.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **`01_eda.png`** | Inspect class balance, bounding-box scale, aspect ratios, and sample XML overlays | Top-left confirms 300 images per defect class (balanced 1,800 total); histograms show typical defect area/shape; bottom-right verifies XML alignment | All 6 defect classes are perfectly balanced (1,260 / 270 / 270 split), with wide variance in defect box area and aspect ratio |
| **`02_eval.png`** | Visually compare preprocessing, edge maps, and final contour boxes against ground truth | Green boxes are ground-truth XML annotations; red boxes are predicted contours from Canny + morphological closing | Bilateral + CLAHE cleans surface grain cleanly; filling external contours captures defect extent far better than raw 1-pixel edge maps |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:**
  - `clipLimit` / `tileGridSize` (CLAHE): Raising `clipLimit` boosts faint cracks but amplifies surface grain.
  - `d`, `sigmaColor`, `sigmaSpace` (Bilateral): Higher `sigmaColor` smooths textured background more aggressively.
  - `threshold1`, `threshold2` (Canny): Standard ratio is `1:2` or `1:3` (e.g., `60, 150`); tune via validation F1.
  - `kernel` size & `min_area` (Morphology/Contours): Controls merging of nearby crack segments and noise rejection.
- **False-Positive vs. False-Negative Cost:** In steel manufacturing QA, a **false negative** (shipping a cracked strip) is far costlier than a **false positive** (flagging a clean strip for secondary review), so tune thresholds toward higher recall.
- **Deployment Notes:** Pure OpenCV runs cleanly on edge CPUs (Raspberry Pi, industrial PLC gateways) with C++/Python bindings and deterministic latency — no GPU or quantization needed.
- **Known Failure Modes:** Heavy glare/reflections mimicking patches; ultra-faint `crazing` cracks blending into background texture; non-defect water stains triggering edges.
- **Next Steps:** Combine classical edge/texture features (LBP, Gabor, HOG) with a lightweight SVM/Random Forest classifier, or compare directly against a YOLOv8/U-Net detector.

---

## 8. Interview / Viva Q&A

**Q1. Why use Bilateral filtering instead of Gaussian blur before Canny on steel surfaces?**
Gaussian blur averages all neighboring pixels purely by spatial distance, smearing thin scratches and lowering edge sharpness. Bilateral filtering weights neighbors by both spatial distance and intensity similarity, smoothing flat grainy background while preserving sharp defect boundaries.

**Q2. How do Canny's `threshold1` and `threshold2` work together?**
Pixels with gradient magnitude above `threshold2` are definite ("strong") edges. Pixels below `threshold1` are discarded. Pixels between them ("weak" edges) survive only if connected to a strong edge via hysteresis tracking, preventing broken contours without admitting isolated noise.

**Q3. Why evaluate contour boxes with IoU against XML boxes instead of pixel accuracy?**
Defects often occupy a small fraction of the steel strip. A trivial model predicting "all background" gets high pixel accuracy while missing every defect. IoU and F1 penalize both missed defect regions and false alarms directly.

### General Topic Interview Questions

**Q4. What is the difference between morphological Opening and Closing?**
Opening is erosion followed by dilation — it removes small bright noise specks while preserving larger foreground objects. Closing is dilation followed by erosion — it fills small dark holes and bridges narrow gaps in broken contours.

**Q5. Why is HSV or Lab preferred over BGR/RGB for color-based thresholding?**
In BGR/RGB, illumination changes shift all three channels simultaneously. HSV and Lab separate brightness (`V` or `L*`) from color information (`H, S` or `a*, b*`), allowing lighting-robust color masks and contrast enhancement.

**Q6. What is the difference between Sobel and Laplacian edge operators?**
Sobel uses first-order derivatives ($G_x, G_y$) to measure edge strength and direction, giving thicker directional responses. Laplacian uses second-order derivatives ($\nabla^2 I$) to find zero-crossings isotropically, highlighting fine detail but amplifying high-frequency noise unless smoothed first (LoG).
**Q7. What is the difference between Gaussian, Median, and Bilateral filtering?**
Gaussian blur is linear and smooths all edges uniformly. Median filtering replaces each pixel with the neighborhood median, removing salt-and-pepper impulse noise while keeping step edges. Bilateral filtering weights both spatial distance and intensity difference, denoising flat regions while preserving sharp borders.

**Q8. Why is the Canny edge detector generally preferred over Sobel alone?**
Sobel computes noisy first-order gradients that yield thick, broken edge maps. Canny adds Gaussian smoothing, Non-Maximum Suppression (thinning edges to 1 pixel), and double-threshold hysteresis to link weak edge segments only when connected to strong edges.

---

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr><th>Concept</th><th>Variant / Subtype</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong>Color Spaces</strong></td>
      <td>BGR / RGB</td>
      <td>Device-oriented additive channels; OpenCV defaults to BGR while Matplotlib/PIL use RGB.</td>
    </tr>
    <tr>
      <td>HSV</td>
      <td>Separates Hue and Saturation from Value (brightness) for lighting-invariant thresholding.</td>
    </tr>
    <tr>
      <td>CIE Lab</td>
      <td>Perceptually uniform space isolating lightness (L*) from opponent color channels (a*, b*).</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Smoothing Filters</strong></td>
      <td>Gaussian Blur</td>
      <td>Linear separable bell-curve smoothing; fast for Gaussian noise but blurs sharp edges.</td>
    </tr>
    <tr>
      <td>Median Filter</td>
      <td>Non-linear neighborhood median; removes salt-and-pepper noise while keeping step edges.</td>
    </tr>
    <tr>
      <td>Bilateral Filter</td>
      <td>Edge-preserving filter weighting both spatial distance and intensity difference.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Edge Detectors</strong></td>
      <td>Sobel</td>
      <td>First-order gradient kernels (G<sub>x</sub>, G<sub>y</sub>) yielding magnitude and orientation.</td>
    </tr>
    <tr>
      <td>Laplacian / LoG</td>
      <td>Second-order isotropic derivative sensitive to fine texture and zero-crossings.</td>
    </tr>
    <tr>
      <td>Canny</td>
      <td>Smoothing + Sobel + NMS thinning + double-threshold hysteresis edge tracking.</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>Morphological Ops</strong></td>
      <td>Erosion</td>
      <td>Shrinks bright foreground regions and eliminates isolated noise specks.</td>
    </tr>
    <tr>
      <td>Dilation</td>
      <td>Expands bright regions and connects nearby fragmented edges.</td>
    </tr>
    <tr>
      <td>Opening</td>
      <td>Erosion followed by dilation; cleans small foreground noise without major shrinkage.</td>
    </tr>
    <tr>
      <td>Closing</td>
      <td>Dilation followed by erosion; fills small internal holes and closes broken contours.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Contrast Enhancement</strong></td>
      <td>Global Histogram Eq.</td>
      <td>Stretches intensity CDF globally; simple but can amplify background noise.</td>
    </tr>
    <tr>
      <td>CLAHE</td>
      <td>Tile-wise adaptive equalization with histogram clipping to control noise amplification.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Classical Features</strong></td>
      <td>Hough Transform</td>
      <td>Voting in parameter space (&rho;, &theta;) to detect lines or circles despite partial occlusion.</td>
    </tr>
    <tr>
      <td>SIFT / ORB</td>
      <td>Scale- and rotation-invariant keypoint detectors and descriptors for matching and alignment.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

```bash
# Local Jupyter
cd 01-Image-Processing
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

- **Kaggle Credentials:** Set `KAGGLE_API_TOKEN` in your environment, or place `access_token` / `kaggle.json` in `~/.kaggle/`. On Google Colab, `walkthrough.ipynb` prompts you to upload `kaggle.json` automatically if no token is detected.
- **Expected Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`.
