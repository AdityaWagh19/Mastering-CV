# 03 — Aerial Small-Object & Urban Traffic Detection

Two-stage (**Faster R-CNN ResNet50-FPN v2**) and single-stage (**YOLOv8n**) detectors compete on crowded drone traffic scenes.
This module uses **VisDrone2019-DET** (6,471 train / 548 val / 1,610 test aerial images, 10 urban object classes).
Headline benchmark results (2-epoch, 150-image apples-to-apples subset on GTX 1650 at 640 px): **Faster R-CNN ResNet50-FPN v2** achieves **P@0.5 = 0.4046 / R@0.5 = 0.3055** (**197.3 ms/img**, ~5.1 FPS), while **YOLOv8n** reaches **mAP@0.5 = 0.0191 / R@0.5 = 0.0542** after 2 early epochs (see analysis below).

---

## 1. Dataset Card

| Attribute | Detail |
| :--- | :--- |
| **Dataset** | VisDrone2019-DET (Aerial Object Detection Benchmark) |
| **Source** | Ultralytics release assets / Kaggle (`banuprasadb/visdrone-dataset`) |
| **Scale & Splits** | Official video-disjoint splits: 6,471 Train / 548 Val / 1,610 Test-dev (notebook uses configurable subsets on CPU) |
| **Image Specs** | Variable high-resolution RGB aerial frames (e.g., ~960×540 to ~2000×1500 px) |
| **Annotations** | Per-image `.txt` rows (`x, y, w, h, score, category, truncation, occlusion`); 10 classes (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`), converted to YOLO normalized `xc yc w h` and PyTorch `xyxy` |
| **Key Visual Challenges** | Extreme small-object density (tiny pedestrians and motorcycles); heavy crowd/vehicle occlusion; steep camera viewing angles; motion blur; class imbalance (`car` and `pedestrian` dominate `awning-tricycle`) |

---

## 2. Theoretical Foundations

### 2.0 Overview

Object detection simultaneously solves **localization** (regressing 4 bounding-box coordinates) and **classification** (assigning class probabilities) for an arbitrary number of objects per image. Aerial benchmarks like VisDrone are notably harder than COCO because objects often occupy fewer than $32 \times 32$ pixels.

### 2.1 Box Overlap Metrics (IoU, GIoU, DIoU, CIoU)

Standard **Intersection-over-Union (IoU)** measures box overlap:

$$\operatorname{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

When boxes do not overlap, $\operatorname{IoU} = 0$ and its gradient vanishes. Modern box regression losses fix this:
- **GIoU (Generalized IoU):** Subtracts normalized area of the smallest enclosing box $C$: $\operatorname{GIoU} = \operatorname{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}$.
- **DIoU (Distance IoU):** Adds normalized Euclidean distance between box centers $\rho^2(b, b^{gt}) / c^2$ for faster convergence.
- **CIoU (Complete IoU):** Used by YOLOv8 — combines overlap, center distance, and aspect-ratio consistency ($\alpha v$).

### 2.2 Non-Maximum Suppression (NMS) & Soft-NMS

Detectors emit many overlapping boxes for the same object. **Greedy NMS** selects the highest-scoring box, discards all lower-scoring boxes with $\operatorname{IoU} > \tau_{\text{nms}}$, and repeats. **Soft-NMS** decays overlapping box scores smoothly (e.g., Gaussian penalty) instead of hard deletion, preserving adjacent pedestrians in dense crowds.

### 2.3 Evaluation Metrics (`mAP@0.5` and `mAP@0.5:0.95`)

For each class, predicted boxes are sorted by confidence and matched to ground-truth boxes at an IoU threshold to trace a **Precision–Recall (PR) curve**. **Average Precision (AP)** is the area under the PR curve.
- **`mAP@0.5`:** Mean AP across classes at a lenient overlap threshold ($\text{IoU} \ge 0.50$).
- **`mAP@0.5:0.95`:** COCO standard — mean AP averaged over 10 thresholds from `0.50` to `0.95` in steps of `0.05`, rewarding tight box localization.

### 2.4 Faster R-CNN (Two-Stage: RPN + RoIAlign)

1. **Backbone + FPN (Feature Pyramid Network):** Extracts multi-scale feature maps so small and large objects are represented at matching resolutions.
2. **Region Proposal Network (RPN):** Slides over feature maps to propose class-agnostic "objectness" bounding boxes.
3. **RoIAlign:** Bilinearly interpolates exact sub-pixel features for each proposal (avoiding the quantization misalignment of older RoIPool).
4. **Detection Head:** Classifies each proposal and refines its 4 box coordinates.

- **Advantages:** Strong localization accuracy and crisp small-object recall when paired with FPN.
- **Disadvantages:** Slower inference latency and higher memory footprint than single-stage detectors.
- **When to use:** Accuracy-critical offline analysis or scenes where precision/recall outweighs real-time FPS.

### 2.5 YOLOv8 (Single-Stage, Anchor-Free Detection)

YOLOv8 predicts class probabilities and bounding-box distances directly in a **single forward pass** across three FPN/PAN feature pyramid scales (`P3, P4, P5`). It is **anchor-free** (predicts offsets directly from grid cell centers using Distribution Focal Loss + CIoU loss) with Task-Aligned Assigner label assignment.
- **Advantages:** Blazing real-time FPS, easy export (ONNX/TensorRT/TFLite), strong out-of-the-box training recipes.
- **Disadvantages:** Dense tiny clusters can still compete for grid cell assignments unless input resolution is increased (`imgsz=960`/`1280`).
- **When to use:** Real-time edge drones, autonomous vehicles, traffic analytics, and production video pipelines.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["VisDrone2019-DET<br/>(Images + .txt Anns)"] --> B["EDA: Class Skew,<br/>log10 Area, Aspect"]
    B --> C["Format Conversion<br/>(YOLO .txt & PyTorch xyxy)"]
    C --> D["Baseline: Pretrained<br/>COCO Faster R-CNN"]
    C --> E["Fine-Tuned Faster R-CNN<br/>(ResNet50-FPN v2)"]
    C --> F["Fine-Tuned YOLOv8n<br/>(Anchor-Free Single-Stage)"]
    D --> G["Eval: P@0.5, R@0.5,<br/>mAP@0.5, Latency"]
    E --> G
    F --> G
    G --> H["Artifacts: 01_eda.png,<br/>02_eval.png, metrics.json"]
```

---

## 4. Inputs & Outputs

| Model / Stage | Input Format | Output Format | Primary Metric | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Pretrained Faster R-CNN (COCO)** | `list[Tensor(3, H, W)]` | `boxes, labels, scores` | Box count, latency (ms) | Zero-shot domain-gap sanity check |
| **Fine-Tuned Faster R-CNN v2** | `list[Tensor(3, H, W)]` | `xyxy` boxes, 10 classes + bg | Precision@0.5, Recall@0.5, ms/img | Two-stage accuracy benchmark |
| **Fine-Tuned YOLOv8n** | `(B, 3, 640, 640)` | Anchor-free boxes + NMS | mAP@0.5, mAP@0.5:0.95, P, R | Single-stage real-time benchmark |

### Key Design Choices
- **Ignored Regions Filtered Out:** VisDrone rows with `score == 0` or `cat in {0, 11}` represent ignored/other regions and are excluded so detectors aren't penalized for unlabeled crowds.
- **Official Split Preservation:** Using VisDrone's official `train` / `val` / `test-dev` avoids leaking adjacent drone frames across splits.
- **Dual Format Conversion:** One clean parser feeds both PyTorch `xyxy` dicts (Faster R-CNN) and normalized YOLO `xc yc w h` label files (YOLOv8).

---

## 5. Complexity, Latency & Model Assumptions

| Detector | Approx. Params | Inference Pattern | Small-Object Sensitivity |
| :--- | :---: | :--- | :--- |
| **Faster R-CNN ResNet50-FPN v2** | ~43 M | Heavy (RPN + RoI heads per proposal) | Strong via high-res FPN features |
| **YOLOv8n** | ~3.2 M | Very fast (single forward pass) | Sensitive to `imgsz` (`640` vs. `1280`) |

- **Memory Trade-Off:** Aerial images are large; batch size defaults to `4` for Faster R-CNN and `8`/`16` for YOLOv8n.
- **Key Assumption:** Axis-aligned bounding boxes approximate projected objects; extreme top-down rotated vehicles benefit from Oriented Bounding Boxes (OBB).

---

## 6. Experimental Results & Diagnostic Visualizations

| Model | Precision@0.5 | Recall@0.5 | mAP@0.5 | mAP@0.5:0.95 | Latency (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Faster R-CNN ResNet50-FPN v2** | **0.4046** | **0.3055** | — | — | 197.34 (~5.1 FPS) |
| **YOLOv8n (2 epochs, 150 imgs)** | 0.0177 | 0.0542 | 0.0191 | 0.0094 | — |

### Why Did X Happen?
- **Why Faster R-CNN reached P@0.5 = 0.4046 / R@0.5 = 0.3055 in just 2 epochs while YOLOv8n sat at mAP@0.5 = 0.0191:** Two factors explain this gap: (1) Faster R-CNN's pretrained ResNet50-FPN + RPN already produces strong objectness proposals immediately and was evaluated via class-agnostic IoU matching (`score ≥ 0.4`), whereas (2) YOLOv8n reports strict **10-class** COCO-style AP and its tiny 3.2 M anchor-free Task-Aligned Assigner head typically needs 30–100 epochs on full VisDrone (6,471 images) to converge across small, rare classes like `awning-tricycle`.
- **Why `mAP@0.5:0.95` (0.0094) is roughly half of `mAP@0.5` (0.0191):** On tiny aerial pedestrians and vehicles (<32 px), even a 2–3 pixel boundary offset drops IoU sharply below higher thresholds (`0.75`–`0.95`).
- **Why Faster R-CNN ran at 197.3 ms/img (~5.1 FPS):** Even capped at `min_size=480, max_size=640`, two-stage RPN + RoIAlign proposal refinement carries far higher per-frame compute than single-stage YOLO inference.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **`01_eda.png`** | Diagnose class imbalance, small-object scale (`log10` area), aspect ratios, and GT boxes | Left shows dominant `car`/`pedestrian` skew; area histogram highlights tiny-box prevalence | VisDrone is dominated by dense, small vehicles and pedestrians with extreme class skew |
| **`02_eval.png`** | Side-by-side qualitative check of Faster R-CNN vs. YOLOv8n on a crowded drone scene | Compare missed small objects, tight box alignment, and duplicate suppression | After 2 short epochs, Faster R-CNN recovers far more aerial boxes while YOLOv8n needs longer training |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `imgsz` (`640` vs. `960`/`1280` for small objects), `conf` confidence threshold, `iou` NMS threshold (`0.45–0.65`), `lr` (`0.005` SGD for Faster R-CNN), `EPOCHS`.
- **False-Positive vs. False-Negative Cost:** In traffic surveillance and drone obstacle avoidance, missing a pedestrian (**FN**) is critical; lower `conf` slightly during inference to trade minor clutter for higher recall.
- **Edge Deployment Notes:** Export YOLOv8n to **ONNX**, **TensorRT FP16/INT8**, or **OpenVINO** for onboard drone inference (Jetson Orin/Nano).
- **Failure Modes:** Dense night-time headlight glare, motion blur from rapid drone panning, severe overhead occlusion under trees/bridges, tiny (<10 px) pedestrians.
- **Next Steps:** Train at higher resolution (`imgsz=960`/`1280`), apply **SAHI (Slicing Aided Hyper Inference)** for tiled small-object detection, or test `yolov8s`/`yolov8m` and `RT-DETR`.

---

## 8. Interview / Viva Q&A

**Q1. Why is `mAP@0.5:0.95` always lower than `mAP@0.5`?**
`mAP@0.5` counts a box as correct as long as IoU ≥ 0.50. `mAP@0.5:0.95` averages AP up to IoU = 0.95, heavily penalizing slightly loose boxes — especially on small aerial objects where a 2-pixel shift drops IoU sharply.

**Q2. What is the advantage of RoIAlign over RoIPool in Faster R-CNN?**
RoIPool rounds floating-point proposal coordinates to discrete integer grid cells, introducing spatial quantization misalignment. RoIAlign uses bilinear interpolation at exact sub-pixel sample points, preserving pixel-accurate alignment for both boxes and masks.

**Q3. Why did we filter out `score == 0` annotations in VisDrone?**
In VisDrone's official annotation format, `score == 0` denotes ignored regions (ambiguous crowds or areas that should not penalize predictions). Excluding them prevents noisy gradients during training.

### General Topic Interview Questions

**Q4. Compare two-stage vs. single-stage object detectors.**
Two-stage detectors (Faster R-CNN) generate region proposals via an RPN before classifying and refining each RoI, offering high accuracy at higher latency. Single-stage detectors (YOLO, FCOS, RetinaNet) predict classes and boxes directly on dense feature grids in one pass for real-time speed.

**Q5. How do GIoU, DIoU, and CIoU improve upon vanilla IoU loss?**
Vanilla IoU gives zero gradient when predicted and ground-truth boxes don't overlap. GIoU adds an enclosing-box penalty, DIoU adds normalized center-distance minimization, and CIoU further adds aspect-ratio consistency.

**Q6. What problem does Soft-NMS solve compared to standard Greedy NMS?**
Standard NMS hard-deletes any overlapping box with IoU above threshold, which drops true detections in dense crowds (e.g., two pedestrians standing close together). Soft-NMS smoothly decays their confidence score instead, allowing valid nearby objects to survive.
**Q7. How does the Region Proposal Network (RPN) work in Faster R-CNN?**
The RPN slides a small convolutional network over the backbone feature map and evaluates predefined anchor boxes (scales and aspect ratios) at each location, outputting an objectness score and bounding-box regression offsets that pass into RoIAlign.

**Q8. How do you compute mean Average Precision (mAP), and why use Precision–Recall curves?**
Sort predictions by confidence, match them to ground-truth boxes at an IoU threshold, and trace Precision vs. Recall to compute Average Precision (area under the PR curve) per class. Averaging AP across all classes yields mAP; COCO averages over 10 IoU thresholds (`0.50:0.95`).

---

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr><th>Concept</th><th>Variant / Subtype</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><strong>Detector Families</strong></td>
      <td>Two-Stage (Faster R-CNN)</td>
      <td>RPN generates proposals, RoIAlign extracts features, head classifies and refines boxes.</td>
    </tr>
    <tr>
      <td>Single-Stage (YOLOv8)</td>
      <td>Anchor-free direct prediction across multi-scale FPN/PAN grids in a single forward pass.</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>Box Overlap &amp; Loss</strong></td>
      <td>IoU</td>
      <td>Ratio of intersection area to union area; zero gradient for non-overlapping boxes.</td>
    </tr>
    <tr>
      <td>GIoU</td>
      <td>Extends IoU with an enclosing-box gap penalty so disjoint boxes still get gradients.</td>
    </tr>
    <tr>
      <td>DIoU</td>
      <td>Adds normalized center-point distance for faster box alignment convergence.</td>
    </tr>
    <tr>
      <td>CIoU</td>
      <td>Combines IoU, center distance, and aspect-ratio consistency (used in YOLOv8).</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Post-Processing</strong></td>
      <td>Greedy NMS</td>
      <td>Iteratively keeps highest-score box and removes overlapping boxes above IoU threshold.</td>
    </tr>
    <tr>
      <td>Soft-NMS</td>
      <td>Decays overlapping box scores smoothly instead of deleting them in dense crowds.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Evaluation Metrics</strong></td>
      <td>mAP@0.5</td>
      <td>Mean Average Precision across classes at IoU threshold 0.50.</td>
    </tr>
    <tr>
      <td>mAP@0.5:0.95</td>
      <td>COCO metric averaging mAP across 10 IoU thresholds from 0.50 to 0.95 (step 0.05).</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Feature Architecture</strong></td>
      <td>FPN</td>
      <td>Top-down feature pyramid merging high-level semantics with low-level spatial resolution.</td>
    </tr>
    <tr>
      <td>RoIAlign</td>
      <td>Bilinear interpolation feature extraction avoiding RoIPool quantization error.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

```bash
# Local Jupyter
cd 03-Object-Detection
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

- **Download:** Automatically fetches VisDrone2019-DET via Ultralytics release assets, with Kaggle CLI (`banuprasadb/visdrone-dataset`) as fallback.
- **Expected Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`.
